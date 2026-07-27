"""Run both language sides over a pair corpus and emit one comparable record.

This is the seam where the two halves meet. Each side is parsed independently,
grounded, compared, and reported together with the coverage numbers that say how
much of the comparison rested on successfully parsed material. Nothing here
decides whether a pair is a good formalization; it produces the features that
:mod:`nlfl.eval` and the downstream clustering harness judge.

Parses are cached per entity because a corpus of 949 pairs contains only 802
distinct natural-language statements and 937 distinct declarations -- the same NL
node is formalized by several Lean declarations.

Usage:
    from nlfl import pipeline
    rows, report = pipeline.run("formalizes_multi_export/combined_pairs.json")
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import ir
from .fl import decl as fl_decl
from .fl import parse as fl_parse
from .ground import nameindex
from .ir import Node
from .metrics import rulebased, structural
from .nl import cnl


@dataclass
class PairRecord:
    """One natural-language / formal-language pair and its features."""

    instance_id: str
    nl_id: str
    fl_id: str
    fl_name: str
    fl_kind: str
    fl_module: str
    source_database: str
    features: dict[str, float]
    coverage: dict[str, float]
    label: str = "positive"

    def as_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "instance_id": self.instance_id,
            "nl_id": self.nl_id,
            "fl_id": self.fl_id,
            "fl_name": self.fl_name,
            "fl_kind": self.fl_kind,
            "fl_module": self.fl_module,
            "source_database": self.source_database,
            "label": self.label,
        }
        row.update(self.features)
        row.update(self.coverage)
        return row


@dataclass
class Report:
    """Coverage and failure accounting for a whole run.

    Kept separate from the feature rows because these numbers qualify every
    metric derived from them: a pair whose formal side did not parse should not be
    read as a pair whose languages disagree.
    """

    pairs: int = 0
    nl_entities: int = 0
    fl_entities: int = 0
    counters: Counter[str] = field(default_factory=Counter)
    failures: Counter[str] = field(default_factory=Counter)

    def rate(self, numerator: str, denominator: int) -> float:
        return self.counters[numerator] / denominator if denominator else float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {
            "pairs": self.pairs,
            "nl_entities": self.nl_entities,
            "fl_entities": self.fl_entities,
            "fl_surface_parse_rate": self.rate("fl_surface_parsed", self.fl_entities),
            "nl_sentence_match_rate": (
                1.0 - self.counters["nl_unmatched_sentences"] /
                self.counters["nl_sentences"]
                if self.counters["nl_sentences"] else float("nan")
            ),
            "nl_grounding_rate": self.rate("grounded_terms",
                                           self.counters["unknown_terms"]),
            "binders_recovered_share": (
                self.counters["recovered_binders"] /
                (self.counters["stated_binders"] + self.counters["recovered_binders"])
                if (self.counters["stated_binders"] +
                    self.counters["recovered_binders"]) else float("nan")
            ),
            "counters": dict(self.counters),
            "failures": dict(self.failures),
        }

    def summary(self) -> str:
        data = self.to_dict()
        lines = [
            f"pairs                     {data['pairs']}",
            f"distinct NL statements    {data['nl_entities']}",
            f"distinct FL declarations  {data['fl_entities']}",
            "",
            f"FL surface parse rate     {data['fl_surface_parse_rate']:.1%}",
            f"NL sentence match rate    {data['nl_sentence_match_rate']:.1%}",
            f"NL grounding rate         {data['nl_grounding_rate']:.1%}",
            f"binders only in telescope {data['binders_recovered_share']:.1%}",
        ]
        if self.failures:
            lines.append("")
            lines.append("failures:")
            lines.extend(f"  {count:5d}  {reason}"
                         for reason, count in self.failures.most_common(8))
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Per-side parsing, cached
# ---------------------------------------------------------------------------


@dataclass
class Parsed:
    """A parsed side of one pair, with the coverage facts about it."""

    tree: Node
    stats: dict[str, int]
    error: str | None = None


class Engine:
    """Parses, grounds and compares; caches each side by entity id."""

    def __init__(self, *, grounder: nameindex.Grounder | None = None,
                 model: str | None = None) -> None:
        self.grounder = grounder if grounder is not None else nameindex.build()
        self.model = model
        self._nl: dict[str, Parsed] = {}
        self._fl: dict[str, Parsed] = {}

    # -- sides -------------------------------------------------------------

    def natural(self, properties: Mapping[str, Any]) -> Parsed:
        key = str(properties.get("id") or "")
        if key in self._nl:
            return self._nl[key]
        try:
            kwargs = {"model": self.model} if self.model else {}
            result = cnl.from_content(str(properties.get("content") or ""), **kwargs)
            stats = dict(result.stats)
            grounding: dict[str, int] = {}
            tree = nameindex.ground_tree(result.tree, self.grounder, stats=grounding)
            stats.update(grounding)
            parsed = Parsed(tree, stats)
        except Exception as error:  # a parse failure must not lose the pair
            parsed = Parsed(Node("Hole", "", (), src="nl:text"), {},
                            f"{type(error).__name__}: {error}")
        self._nl[key] = parsed
        return parsed

    def formal(self, properties: Mapping[str, Any]) -> Parsed:
        key = str(properties.get("id") or properties.get("name") or "")
        if key in self._fl:
            return self._fl[key]
        try:
            result = fl_decl.from_properties(properties)
            parsed = Parsed(result.tree, dict(result.stats),
                            result.surface_error)
        except Exception as error:
            parsed = Parsed(Node("Hole", "", (), src="fl:telescope"), {},
                            f"{type(error).__name__}: {error}")
        self._fl[key] = parsed
        return parsed

    # -- comparison --------------------------------------------------------

    def compare(self, nl: Parsed, fl: Parsed) -> dict[str, float]:
        features = rulebased.compare(nl.tree, fl.tree)
        features.update(structural.compare(nl.tree, fl.tree))
        return features

    def coverage(self, nl: Parsed, fl: Parsed) -> dict[str, float]:
        """Facts about how much of each side was understood."""
        nl_sentences = nl.stats.get("sentences", 0)
        nl_unmatched = nl.stats.get("unmatched_sentences", 0)
        unknown = nl.stats.get("unknown_terms", 0)
        stated = fl.stats.get("stated_binders", 0)
        recovered = fl.stats.get("recovered_binders", 0)
        return {
            "cov_nl_parsed": float(nl.error is None),
            "cov_fl_parsed": float(fl.error is None),
            "cov_fl_surface_parsed": float(fl.stats.get("surface_parsed", 0)),
            "cov_nl_clause_match": (
                (nl_sentences - nl_unmatched) / nl_sentences
                if nl_sentences else float("nan")
            ),
            "cov_nl_math_resolved": (
                1.0 - nl.stats.get("math_spans_unused", 0) /
                nl.stats.get("math_spans", 1)
                if nl.stats.get("math_spans") else float("nan")
            ),
            "cov_nl_grounded": (
                nl.stats.get("grounded_terms", 0) / unknown
                if unknown else float("nan")
            ),
            "cov_fl_binders_stated": (
                stated / (stated + recovered) if (stated + recovered)
                else float("nan")
            ),
            "cov_fl_truncated": float(fl.stats.get("truncated", 0) > 0),
        }


# ---------------------------------------------------------------------------
# Corpus driver
# ---------------------------------------------------------------------------


def _instance_id(pair: Mapping[str, Any], index: int) -> str:
    edge = pair.get("formalizes_edge") or {}
    return str(edge.get("id") or f"pair-{index:05d}")


def run(corpus: str | Path, *, engine: Engine | None = None,
        limit: int | None = None,
        pairs: Sequence[Mapping[str, Any]] | None = None,
        ) -> tuple[list[PairRecord], Report]:
    """Compare every pair in the corpus export.

    Pass ``pairs`` to score constructed negatives with the same code path that
    scores the positives -- using a different path for negatives would make the
    evaluation measure the code, not the metrics.
    """
    records: list[PairRecord] = []
    report = Report()
    active = engine if engine is not None else Engine()

    if pairs is None:
        payload = json.loads(Path(corpus).read_text())
        pairs = payload[:limit] if limit else payload

    for index, pair in enumerate(pairs):
        nl_properties = pair["natural_language_entity"]["properties"]
        fl_properties = pair["formal_language_entity"]["properties"]

        nl_parsed = active.natural(nl_properties)
        fl_parsed = active.formal(fl_properties)

        features = active.compare(nl_parsed, fl_parsed)
        coverage = active.coverage(nl_parsed, fl_parsed)

        records.append(PairRecord(
            instance_id=_instance_id(pair, index),
            nl_id=str(nl_properties.get("id") or ""),
            fl_id=str(fl_properties.get("id") or ""),
            fl_name=str(fl_properties.get("name") or ""),
            fl_kind=str(fl_properties.get("kind") or ""),
            fl_module=str(fl_properties.get("module") or ""),
            source_database=str(pair.get("source_database") or ""),
            features=features,
            coverage=coverage,
            label=str(pair.get("label") or "positive"),
        ))
        report.pairs += 1
        if nl_parsed.error:
            report.failures[f"nl: {nl_parsed.error[:60]}"] += 1
        if fl_parsed.error:
            report.failures[f"fl: {fl_parsed.error[:60]}"] += 1

    report.nl_entities = len(active._nl)
    report.fl_entities = len(active._fl)
    for parsed in active._nl.values():
        for key in ("sentences", "unmatched_sentences", "unknown_terms",
                    "grounded_terms", "unresolved_terms", "opaque_terms",
                    "math_spans", "math_spans_unused"):
            report.counters[f"nl_{key}" if key.startswith("sent") or
                            key.startswith("unmatched") or key.startswith("math")
                            else key] += parsed.stats.get(key, 0)
    for parsed in active._fl.values():
        report.counters["fl_surface_parsed"] += parsed.stats.get("surface_parsed", 0)
        report.counters["stated_binders"] += parsed.stats.get("stated_binders", 0)
        report.counters["recovered_binders"] += parsed.stats.get(
            "recovered_binders", 0)
        report.counters["fl_truncated"] += int(parsed.stats.get("truncated", 0) > 0)
    return records, report


# ---------------------------------------------------------------------------
# Feature manifest
# ---------------------------------------------------------------------------

# Blocks named to extend the existing manifest in
# .codex_sandbox/nonbipartite_research/experiments/feature_manifest.json, which
# already carries graph_abs / lean_abs / align_abs and their *_rel transforms.
BLOCKS: dict[str, tuple[str, ...]] = {
    "tree_quant": tuple(n for n in rulebased.FEATURE_NAMES if n.startswith("quant_")),
    "tree_symbol": tuple(n for n in rulebased.FEATURE_NAMES if n.startswith("symbol_")),
    "tree_name": tuple(n for n in rulebased.FEATURE_NAMES if n.startswith("name_")),
    "tree_lexical": tuple(n for n in rulebased.FEATURE_NAMES if n.startswith("lex_")),
    "tree_shape": tuple(n for n in rulebased.FEATURE_NAMES if n.startswith("size_")),
    "tree_struct": structural.FEATURE_NAMES,
    # Per-side unresolved-node fractions: reported as features so a pair where
    # one side barely parsed is identifiable as such rather than reading as
    # disagreement between the languages.
    "tree_parse_quality": tuple(n for n in rulebased.FEATURE_NAMES
                                if n.startswith("cov_")),
}

FEATURE_NAMES: tuple[str, ...] = rulebased.FEATURE_NAMES + structural.FEATURE_NAMES
COVERAGE_NAMES: tuple[str, ...] = (
    "cov_nl_parsed", "cov_fl_parsed", "cov_fl_surface_parsed",
    "cov_nl_clause_match", "cov_nl_math_resolved", "cov_nl_grounded",
    "cov_fl_binders_stated", "cov_fl_truncated",
)


def relative_features(rows: Sequence[Mapping[str, Any]], *,
                      group_key: str = "nl_id",
                      names: Iterable[str] | None = None,
                      ) -> list[dict[str, float]]:
    """Within-group rank and z-score transforms, matching the manifest's ``*_rel``.

    A formalization is judged against the *alternatives for the same statement*,
    not against the corpus at large: when several declarations formalize one
    lemma, what matters is which of them fits it best.
    """
    import math

    selected = tuple(names) if names is not None else FEATURE_NAMES
    groups: dict[Any, list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(row.get(group_key), []).append(index)

    output: list[dict[str, float]] = [dict() for _ in rows]
    for indices in groups.values():
        for name in selected:
            values = [(index, rows[index].get(name)) for index in indices]
            usable = [(i, float(v)) for i, v in values
                      if isinstance(v, (int, float)) and not math.isnan(float(v))]
            if len(usable) < 2:
                for index, _ in values:
                    output[index][f"rel_rank__{name}"] = float("nan")
                    output[index][f"rel_z__{name}"] = float("nan")
                continue
            ordered = sorted(usable, key=lambda item: item[1])
            ranks: dict[int, float] = {}
            position = 0
            while position < len(ordered):
                end = position
                while (end + 1 < len(ordered)
                       and ordered[end + 1][1] == ordered[position][1]):
                    end += 1
                average = (position + end) / 2 / max(len(ordered) - 1, 1)
                for offset in range(position, end + 1):
                    ranks[ordered[offset][0]] = average
                position = end + 1
            mean = sum(v for _, v in usable) / len(usable)
            variance = sum((v - mean) ** 2 for _, v in usable) / len(usable)
            deviation = math.sqrt(variance)
            for index, value in usable:
                output[index][f"rel_rank__{name}"] = ranks[index]
                output[index][f"rel_z__{name}"] = (
                    (value - mean) / deviation if deviation else 0.0)
            for index, value in values:
                if index not in ranks:
                    output[index][f"rel_rank__{name}"] = float("nan")
                    output[index][f"rel_z__{name}"] = float("nan")
    return output


def manifest() -> dict[str, Any]:
    """Feature manifest fragment describing what this package emits."""
    relative = tuple(f"rel_{kind}__{name}"
                     for name in FEATURE_NAMES for kind in ("rank", "z"))
    return {
        "blocks": {
            **{name: list(members) for name, members in BLOCKS.items()},
            "tree_coverage": list(COVERAGE_NAMES),
            "tree_rel": list(relative),
        },
        "representations": {
            "tree_only": list(FEATURE_NAMES),
            "tree_structural_only": list(structural.FEATURE_NAMES),
            "tree_relative": list(relative),
        },
    }


def write_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> None:
    """Write feature rows, with every column present in every row."""
    import csv

    if not rows:
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})
