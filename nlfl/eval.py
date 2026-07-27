"""Evaluate whether the metrics separate true formalizations from false ones.

The corpus contains only positives -- every pair is a ``FORMALIZES`` edge someone
asserted -- so a metric's value cannot be judged from the corpus alone. Negatives
are constructed at two difficulty levels:

*Hard negatives* pair a statement with a different declaration **from the same
Lean module**. Same topic, same notation, same authors, wrong statement. This is
the discrimination that matters: a metric that only separates measure theory from
number theory has learned the subject, not the formalization.

*Easy negatives* pair across source projects. Any metric failing here is not
measuring anything.

Every feature is scored by AUC, computed exactly from rank statistics. A metric
at 0.5 is noise; below 0.5 it is informative with its sign flipped, which is
reported rather than hidden by taking ``max(auc, 1 - auc)``.

The comparison baseline is the existing pipeline's ``c_NL_to_FL`` and
``jaccard_text`` -- BPE subword overlap between the LaTeX and a rule-informalized
rendering. Beating it is the acceptance criterion.

Usage:
    python3 -m nlfl eval --pairs formalizes_multi_export/combined_pairs.json
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

NAN = float("nan")


# ---------------------------------------------------------------------------
# Negative construction
# ---------------------------------------------------------------------------


def build_negatives(pairs: Sequence[Mapping[str, Any]], *,
                    hard_per_positive: int = 1,
                    easy_per_positive: int = 1,
                    seed: int = 0) -> list[dict[str, Any]]:
    """Pair each statement with declarations it does *not* formalize.

    A candidate is rejected if the same declaration formalizes the statement
    anywhere in the corpus: several declarations legitimately formalize one lemma,
    and counting a true pair as a negative would understate every metric.
    """
    rng = random.Random(seed)

    truth: set[tuple[str, str]] = set()
    by_module: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_database: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for pair in pairs:
        nl = pair["natural_language_entity"]["properties"]
        fl = pair["formal_language_entity"]["properties"]
        truth.add((str(nl.get("id")), str(fl.get("id"))))
        by_module[str(fl.get("module") or "")].append(pair)
        by_database[str(pair.get("source_database") or "")].append(pair)

    negatives: list[dict[str, Any]] = []

    def emit(pair: Mapping[str, Any], donor: Mapping[str, Any], label: str) -> bool:
        nl = pair["natural_language_entity"]
        fl = donor["formal_language_entity"]
        key = (str(nl["properties"].get("id")), str(fl["properties"].get("id")))
        if key in truth:
            return False
        negatives.append({
            "natural_language_entity": nl,
            "formal_language_entity": fl,
            "formalizes_edge": {"id": f"{label}:{key[0]}:{key[1]}"},
            "source_database": pair.get("source_database"),
            "label": label,
        })
        return True

    for pair in pairs:
        module = str(pair["formal_language_entity"]["properties"].get("module") or "")
        siblings = [p for p in by_module.get(module, ())
                    if p["formal_language_entity"]["properties"].get("id")
                    != pair["formal_language_entity"]["properties"].get("id")]
        rng.shuffle(siblings)
        produced = 0
        for donor in siblings:
            if produced >= hard_per_positive:
                break
            if emit(pair, donor, "hard_negative"):
                produced += 1

        database = str(pair.get("source_database") or "")
        others = [p for other, group in by_database.items() if other != database
                  for p in group]
        rng.shuffle(others)
        produced = 0
        for donor in others:
            if produced >= easy_per_positive:
                break
            if emit(pair, donor, "easy_negative"):
                produced += 1

    return negatives


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def auc(positive: Sequence[float], negative: Sequence[float]) -> float:
    """Exact ROC AUC from rank statistics, with ties counted as half.

    Equivalent to the Mann-Whitney U statistic normalized to [0, 1].
    """
    clean_positive = [v for v in positive if v == v]
    clean_negative = [v for v in negative if v == v]
    if not clean_positive or not clean_negative:
        return NAN
    combined = sorted(clean_positive + clean_negative)
    ranks: dict[float, float] = {}
    index = 0
    while index < len(combined):
        end = index
        while end + 1 < len(combined) and combined[end + 1] == combined[index]:
            end += 1
        average = (index + end) / 2 + 1
        ranks[combined[index]] = average
        index = end + 1
    rank_sum = sum(ranks[v] for v in clean_positive)
    n, m = len(clean_positive), len(clean_negative)
    return (rank_sum - n * (n + 1) / 2) / (n * m)


def cohens_d(positive: Sequence[float], negative: Sequence[float]) -> float:
    """Standardized mean difference, for effect size alongside AUC."""
    first = [v for v in positive if v == v]
    second = [v for v in negative if v == v]
    if len(first) < 2 or len(second) < 2:
        return NAN
    mean_a = sum(first) / len(first)
    mean_b = sum(second) / len(second)
    var_a = sum((v - mean_a) ** 2 for v in first) / (len(first) - 1)
    var_b = sum((v - mean_b) ** 2 for v in second) / (len(second) - 1)
    pooled = math.sqrt(((len(first) - 1) * var_a + (len(second) - 1) * var_b) /
                       (len(first) + len(second) - 2))
    return (mean_a - mean_b) / pooled if pooled else NAN


@dataclass(frozen=True)
class FeatureScore:
    """How well one feature separates positives from a negative class."""

    name: str
    auc: float
    effect: float
    coverage: float
    positives: int
    negatives: int

    @property
    def discrimination(self) -> float:
        """Distance from chance, ignoring direction."""
        return abs(self.auc - 0.5) if self.auc == self.auc else NAN

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.name,
            "auc": round(self.auc, 4) if self.auc == self.auc else None,
            "cohens_d": round(self.effect, 4) if self.effect == self.effect else None,
            "coverage": round(self.coverage, 4),
            "n_positive": self.positives,
            "n_negative": self.negatives,
        }


def score_features(rows: Sequence[Mapping[str, Any]], *,
                   feature_names: Sequence[str],
                   negative_label: str) -> list[FeatureScore]:
    """Score every feature on positives against one negative class."""
    positives = [r for r in rows if r.get("label") == "positive"]
    negatives = [r for r in rows if r.get("label") == negative_label]

    scores: list[FeatureScore] = []
    for name in feature_names:
        positive_values = [_number(r.get(name)) for r in positives]
        negative_values = [_number(r.get(name)) for r in negatives]
        usable = sum(1 for v in positive_values + negative_values if v == v)
        total = len(positive_values) + len(negative_values)
        scores.append(FeatureScore(
            name=name,
            auc=auc(positive_values, negative_values),
            effect=cohens_d(positive_values, negative_values),
            coverage=usable / total if total else NAN,
            positives=sum(1 for v in positive_values if v == v),
            negatives=sum(1 for v in negative_values if v == v),
        ))
    scores.sort(key=lambda s: (-(s.discrimination if s.discrimination == s.discrimination
                                else -1), s.name))
    return scores


def _number(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.strip():
        try:
            return float(value)
        except ValueError:
            return NAN
    return NAN


# ---------------------------------------------------------------------------
# Baseline comparison
# ---------------------------------------------------------------------------

BASELINE_NAMES = ("base_c_NL_to_FL", "base_jaccard_text")
_BASELINE_TOKENIZER = Path("final_adapter/tokenizer.json")

# The blueprint scaffold pattern the existing pipeline strips, kept identical so
# the baseline we score is the baseline that exists.
_BASELINE_SCAFFOLD = (
    r"\\begin\{[^}]*\}(?:\[[^\]]*\])?|\\end\{[^}]*\}|\\label\{[^}]*\}"
    r"|\\lean\{[^}]*\}|\\uses\{[^}]*\}|\\leanok\b"
)


class BpeBaseline:
    """The existing comparison: BPE subword set-overlap between raw texts.

    Reimplemented here rather than read from ``combined_features.csv`` because
    that file holds positives only, and a baseline must face the same constructed
    negatives as the metrics it is being compared against. Tokenizer, scaffold
    stripping and set-overlap arithmetic all match
    ``scripts/export-tools/get_features.py``.
    """

    def __init__(self, tokenizer_path: Path = _BASELINE_TOKENIZER) -> None:
        import re

        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.scaffold = re.compile(_BASELINE_SCAFFOLD)
        self._cache: dict[str, frozenset[str]] = {}

    def tokens(self, text: str) -> frozenset[str]:
        if text not in self._cache:
            cleaned = self.scaffold.sub(" ", text.lower())
            self._cache[text] = frozenset(
                self.tokenizer.encode(cleaned).tokens)
        return self._cache[text]

    def score(self, nl_text: str, fl_text: str) -> dict[str, float]:
        first, second = self.tokens(nl_text), self.tokens(fl_text)
        if not first or not second:
            return {name: NAN for name in BASELINE_NAMES}
        shared = len(first & second)
        return {
            "base_c_NL_to_FL": shared / len(first),
            "base_jaccard_text": shared / len(first | second),
        }


def add_baseline(rows: Sequence[dict[str, Any]],
                 pairs: Sequence[Mapping[str, Any]]) -> None:
    """Attach baseline features to scored rows, in place."""
    try:
        baseline = BpeBaseline()
    except Exception:
        return  # tokenizer unavailable; the baseline is optional
    nl_text: dict[str, str] = {}
    fl_text: dict[str, str] = {}
    for pair in pairs:
        nl = pair["natural_language_entity"]["properties"]
        fl = pair["formal_language_entity"]["properties"]
        nl_text[str(nl.get("id"))] = str(nl.get("content") or "")
        fl_text[str(fl.get("id"))] = str(
            fl.get("statement") or fl.get("content") or "")
    for row in rows:
        row.update(baseline.score(nl_text.get(row.get("nl_id", ""), ""),
                                  fl_text.get(row.get("fl_id", ""), "")))


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def complementarity(rows: Sequence[Mapping[str, Any]], *,
                    tree_names: Sequence[str],
                    baseline_names: Sequence[str] = BASELINE_NAMES,
                    negative_label: str = "hard_negative",
                    folds: int = 5, seed: int = 0) -> dict[str, float]:
    """Does the tree comparison carry information the baseline lacks?

    The single-feature AUCs answer "is any one metric better than subword
    overlap", and the honest answer on this corpus is no. But that is the wrong
    question for a feature set: what matters is whether the structural view adds
    signal to what raw lexical overlap already provides.

    Folds are held out **by natural-language statement**, so a statement's other
    formalizations -- and the negatives built from it -- can never appear in both
    training and test. Without that grouping the scores are inflated by leakage,
    since one statement contributes a positive and two negatives sharing identical
    NL text.
    """
    import numpy as np
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    selected = [r for r in rows if r.get("label") in {"positive", negative_label}]
    if not selected:
        return {}
    labels = np.array([1 if r.get("label") == "positive" else 0 for r in selected])
    groups = np.array([str(r.get("nl_id", "")) for r in selected])

    def matrix(names: Sequence[str]) -> Any:
        return np.array([[_number(row.get(name)) for name in names]
                         for row in selected], dtype=float)

    def cross_validated(names: Sequence[str]) -> float:
        if not names:
            return NAN
        features = matrix(names)
        predictions = np.zeros(len(labels))
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True,
                                        random_state=seed)
        for train, test in splitter.split(features, labels, groups):
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(max_iter=2000),
            )
            model.fit(features[train], labels[train])
            predictions[test] = model.predict_proba(features[test])[:, 1]
        return float(roc_auc_score(labels, predictions))

    baseline = cross_validated(list(baseline_names))
    tree = cross_validated(list(tree_names))
    combined = cross_validated(list(baseline_names) + list(tree_names))
    return {
        "baseline_auc": baseline,
        "tree_auc": tree,
        "combined_auc": combined,
        "tree_gain": combined - baseline if combined == combined and
        baseline == baseline else NAN,
        "n_positive": int(labels.sum()),
        "n_negative": int(len(labels) - labels.sum()),
    }


@dataclass
class Evaluation:
    scores: dict[str, list[FeatureScore]]
    counts: dict[str, int]
    coverage: dict[str, float]
    combined: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "counts": self.counts,
            "coverage": {k: (round(v, 4) if v == v else None)
                         for k, v in self.coverage.items()},
            "combined": {label: {k: (round(v, 4) if isinstance(v, float) and v == v
                                     else v) for k, v in stats.items()}
                         for label, stats in self.combined.items()},
            "scores": {label: [s.to_dict() for s in scores]
                       for label, scores in self.scores.items()},
        }

    def summary(self, *, top: int = 12) -> str:
        lines: list[str] = []
        lines.append("counts: " + ", ".join(f"{k}={v}" for k, v in self.counts.items()))
        lines.append("")
        for label, stats in self.combined.items():
            lines.append(f"=== combined discrimination vs {label} "
                         f"(grouped {5}-fold CV) ===")
            lines.append(f"  baseline (subword overlap)   AUC "
                         f"{stats.get('baseline_auc', NAN):.3f}")
            lines.append(f"  tree features only           AUC "
                         f"{stats.get('tree_auc', NAN):.3f}")
            lines.append(f"  baseline + tree              AUC "
                         f"{stats.get('combined_auc', NAN):.3f}")
            lines.append(f"  tree contribution            "
                         f"{stats.get('tree_gain', NAN):+.3f}")
            lines.append("")
        for label, scores in self.scores.items():
            lines.append(f"=== positives vs {label} ===")
            lines.append(f"{'feature':<34} {'AUC':>7} {'d':>7} {'cov':>6}")
            for score in scores[:top]:
                auc_text = f"{score.auc:.3f}" if score.auc == score.auc else "  n/a"
                effect = f"{score.effect:+.2f}" if score.effect == score.effect else "  n/a"
                lines.append(f"{score.name:<34} {auc_text:>7} {effect:>7} "
                             f"{score.coverage:>6.2f}")
            lines.append("")
        return "\n".join(lines)


def evaluate(rows: Sequence[Mapping[str, Any]], *,
             feature_names: Sequence[str]) -> Evaluation:
    """Score every feature against both negative classes."""
    counts = {
        "positive": sum(1 for r in rows if r.get("label") == "positive"),
        "hard_negative": sum(1 for r in rows if r.get("label") == "hard_negative"),
        "easy_negative": sum(1 for r in rows if r.get("label") == "easy_negative"),
    }
    scores = {
        label: score_features(rows, feature_names=feature_names,
                              negative_label=label)
        for label in ("hard_negative", "easy_negative")
        if counts[label]
    }
    coverage: dict[str, float] = {}
    for name in ("cov_fl_surface_parsed", "cov_nl_clause_match",
                 "cov_nl_grounded", "cov_fl_binders_stated", "cov_fl_truncated"):
        values = [_number(r.get(name)) for r in rows if r.get("label") == "positive"]
        usable = [v for v in values if v == v]
        coverage[name] = sum(usable) / len(usable) if usable else NAN
    return Evaluation(scores, counts, coverage)


def evaluate_with_combination(rows: Sequence[Mapping[str, Any]], *,
                              feature_names: Sequence[str],
                              tree_names: Sequence[str]) -> Evaluation:
    """Per-feature scores plus the combined-model comparison."""
    result = evaluate(rows, feature_names=feature_names)
    for label in list(result.scores):
        try:
            result.combined[label] = complementarity(
                rows, tree_names=tree_names, negative_label=label)
        except Exception:
            pass  # scikit-learn unavailable; per-feature scores still stand
    return result


def run(corpus: str | Path, *, limit: int | None = None,
        seed: int = 0, engine: Any | None = None,
        hard_per_positive: int = 1, easy_per_positive: int = 1,
        ) -> tuple[Evaluation, list[dict[str, Any]]]:
    """End-to-end evaluation: parse, construct negatives, score."""
    from . import pipeline

    payload = json.loads(Path(corpus).read_text())
    positives = payload[:limit] if limit else payload
    negatives = build_negatives(positives, seed=seed,
                                hard_per_positive=hard_per_positive,
                                easy_per_positive=easy_per_positive)

    active = engine if engine is not None else pipeline.Engine()
    # Positives and negatives go through one code path, so a difference in scores
    # cannot be an artifact of how they were computed.
    everything = list(positives) + negatives
    records, _ = pipeline.run(corpus, engine=active, pairs=everything)
    rows = [record.as_row() for record in records]
    # The baseline is scored on the same rows so the comparison cannot be an
    # artifact of different data or different negatives.
    add_baseline(rows, everything)
    names = tuple(pipeline.FEATURE_NAMES) + BASELINE_NAMES
    return evaluate_with_combination(rows, feature_names=names,
                                     tree_names=pipeline.FEATURE_NAMES), rows
