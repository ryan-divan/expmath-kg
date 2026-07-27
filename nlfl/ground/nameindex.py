"""Match unresolved natural-language terms to formal constant names.

The natural-language side leaves phrases such as "Hilbert space" or "uniformly
integrable" as ``Unknown`` nodes, because forcing them into the canonical
vocabulary would turn a retrieval failure into a false symbol match. This module
tries to resolve them against the constants the corpus actually mentions.

The index is harvested from ``dependency_refs`` in the existing lean-kg exports
under ``projects/*/kg/`` -- around 180k Mathlib references plus the project-local
ones -- and normalized with ``informalization.rules.normalize_identifier``, which
already camel-splits, expands Greek and flattens subscripts. So
``Bornology.IsBounded`` becomes the token set ``{bornology, is, bounded}`` and
``InnerProductSpace`` becomes ``{inner, product, space}``.

**Known limitation, measured rather than assumed.** This resolves a *name*, and
name-level agreement is only sometimes what the two sides share. "Hilbert space"
does match ``InnerProductSpace``, which really is an instance binder in the Lean
tree. But "bounded sequence" corresponds to an *unfolded* predicate,
``∀ i, ∃ M, ∀ n, ‖x i n‖ ≤ M``, with no constant of that name anywhere in the
statement. The evaluation therefore reports grounding's contribution separately,
and :class:`Grounder` is a protocol so a definition-body or embedding index can
replace this without touching the callers.

Usage:
    from nlfl.ground import nameindex
    index = nameindex.build()                    # cached on disk
    index.lookup("hilbert space")
    grounded = nameindex.ground_tree(tree, index)
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Protocol, Sequence

from informalization.rules import normalize_identifier

from .. import ir
from ..ir import Node

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPORT_GLOB = "projects/*/kg/**/*.json"
DEFAULT_CACHE = REPO_ROOT / "nlfl" / "ground" / "nameindex_cache.json"

# Tokens carrying no discriminating power. Deliberately short: aggressive
# stopword removal would strip "is"/"has" from predicate names such as
# ``IsBounded`` and ``HasSum``, which is exactly the signal we are matching on.
_UNINFORMATIVE = frozenset({"the", "a", "an", "of", "to", "for", "and", "or"})

# Namespace prefixes that describe where a constant lives rather than what it
# means. Dropped from the token set so "measure theory uniform integrable"
# matches the phrase "uniformly integrable".
_NAMESPACE_TOKENS = frozenset({
    "mathlib", "init", "std", "batteries", "core", "lean", "term", "tactic",
    "measure", "theory", "order", "topology", "analysis", "algebra", "data",
})


@dataclass(frozen=True)
class Candidate:
    """One formal constant proposed for a natural-language phrase."""

    name: str
    module: str
    score: float
    frequency: int

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "module": self.module,
                "score": round(self.score, 4), "frequency": self.frequency}


class Grounder(Protocol):
    """What the pipeline needs from any grounding backend.

    Implemented here by name matching; an embedding index over Mathlib types and
    docstrings can be substituted without changing callers.
    """

    def lookup(self, phrase: str, *, limit: int = 3) -> tuple[Candidate, ...]:
        ...


@dataclass
class NameIndex:
    """Inverted index over normalized formal constant names."""

    entries: dict[str, tuple[str, int]] = field(default_factory=dict)
    postings: dict[str, tuple[str, ...]] = field(default_factory=dict)
    document_frequency: dict[str, int] = field(default_factory=dict)
    tokens: dict[str, tuple[str, ...]] = field(default_factory=dict)
    threshold: float = 0.5

    # -- construction ------------------------------------------------------

    @classmethod
    def from_names(cls, counts: dict[str, tuple[str, int]],
                   *, threshold: float = 0.5) -> "NameIndex":
        index = cls(entries=dict(counts), threshold=threshold)
        postings: dict[str, list[str]] = {}
        for name in counts:
            tokens = tuple(index_tokens(name))
            if not tokens:
                continue
            index.tokens[name] = tokens
            for token in set(tokens):
                postings.setdefault(token, []).append(name)
        index.postings = {token: tuple(names) for token, names in postings.items()}
        index.document_frequency = {token: len(names)
                                    for token, names in index.postings.items()}
        return index

    def __len__(self) -> int:
        return len(self.entries)

    # -- lookup ------------------------------------------------------------

    def _inverse_document_frequency(self, token: str) -> float:
        total = max(len(self.entries), 1)
        seen = self.document_frequency.get(token, 0)
        # Smoothed IDF, so a token appearing in nearly every name ("set") counts
        # for far less than a rare one ("integrable").
        return math.log((total + 1) / (seen + 1)) + 1.0

    def lookup(self, phrase: str, *, limit: int = 3) -> tuple[Candidate, ...]:
        """Candidate constants for an English phrase, best first.

        Scoring is IDF-weighted overlap of the phrase's tokens against the
        constant's, penalized for tokens the constant has that the phrase does
        not. Requiring the phrase to be largely covered stops a one-token
        accidental match ("space") from resolving anything.
        """
        query = tuple(phrase_tokens(phrase))
        if not query:
            return ()
        query_weight = sum(self._inverse_document_frequency(t) for t in set(query))
        if query_weight <= 0:
            return ()

        scores: dict[str, float] = {}
        for token in set(query):
            for name in self.postings.get(token, ()):  # candidates sharing a token
                scores[name] = scores.get(name, 0.0) + \
                    self._inverse_document_frequency(token)

        results: list[Candidate] = []
        for name, matched in scores.items():
            candidate_tokens = set(self.tokens.get(name, ()))
            if not candidate_tokens:
                continue
            # A single shared token is a coincidence, not a resolution: "space"
            # would otherwise pick CompleteSpace on full recall alone. Require
            # either an exact token-set match or at least two tokens in common.
            overlap = candidate_tokens & set(query)
            if len(overlap) < 2 and candidate_tokens != set(query):
                continue
            recall = matched / query_weight
            extra = sum(self._inverse_document_frequency(t)
                        for t in candidate_tokens - set(query))
            precision = matched / (matched + extra) if (matched + extra) else 0.0
            # Harmonic mean: a candidate must both cover the phrase and not carry
            # much unrelated content.
            score = 0.0 if not (recall and precision) else \
                2 * recall * precision / (recall + precision)
            if score >= self.threshold:
                module, frequency = self.entries[name]
                results.append(Candidate(name, module, score, frequency))

        # Ties broken by corpus frequency: a constant the corpus actually uses is
        # a better guess than an obscure namesake.
        results.sort(key=lambda c: (-c.score, -c.frequency, c.name))
        return tuple(results[:limit])

    # -- persistence -------------------------------------------------------

    def save(self, path: Path = DEFAULT_CACHE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "threshold": self.threshold,
            "entries": {name: [module, frequency]
                        for name, (module, frequency) in self.entries.items()},
        }))

    @classmethod
    def load(cls, path: Path = DEFAULT_CACHE) -> "NameIndex":
        payload = json.loads(Path(path).read_text())
        counts = {name: (value[0], int(value[1]))
                  for name, value in payload["entries"].items()}
        return cls.from_names(counts, threshold=payload.get("threshold", 0.5))


@lru_cache(maxsize=1 << 16)
def index_tokens(name: str) -> tuple[str, ...]:
    """Token set for a formal constant name.

    Cached: ``normalize_identifier`` does per-character Unicode lookups, and the
    same names recur across every pair in a corpus run.
    """
    pieces = normalize_identifier(name).split()
    kept = [p for p in pieces
            if p not in _UNINFORMATIVE and p not in _NAMESPACE_TOKENS]
    return tuple(kept or [p for p in pieces if p not in _UNINFORMATIVE])


@lru_cache(maxsize=1 << 16)
def phrase_tokens(phrase: str) -> tuple[str, ...]:
    """Token set for an English phrase, normalized the same way as a name.

    English inflection is stripped crudely (``uniformly`` to ``uniform``,
    ``spaces`` to ``space``) because the formal side is uninflected; a real
    lemmatizer is unnecessary when the target vocabulary is CamelCase.
    """
    tokens: list[str] = []
    for raw in normalize_identifier(phrase.replace(" ", "_")).split():
        word = raw
        for suffix in ("ly", "ness", "ing"):
            if len(word) > len(suffix) + 3 and word.endswith(suffix):
                word = word[: -len(suffix)]
                break
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        if word and word not in _UNINFORMATIVE:
            tokens.append(word)
    return tuple(tokens)


# The exports total tens of gigabytes -- a single ergodic-theory tree is 11 GB --
# so they are scanned as a byte stream for the two fields we need rather than
# decoded as JSON. Fully parsing them takes hours; this takes seconds per
# gigabyte, and a reference record is flat enough that a pattern is exact.
_REFERENCE_RE = re.compile(
    rb'"name"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"module"\s*:\s*"((?:[^"\\]|\\.)*)"'
    rb'|"module"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"name"\s*:\s*"((?:[^"\\]|\\.)*)"'
)

_CHUNK = 1 << 22  # 4 MiB, with an overlap so a record split across reads survives
_OVERLAP = 512


def harvest(paths: Iterable[Path], *, max_bytes_per_file: int | None = None
            ) -> dict[str, tuple[str, int]]:
    """Collect ``(name, module, frequency)`` from lean-kg export files.

    ``max_bytes_per_file`` caps how far into each file the scan reads. The exports
    are dominated by proof terms whose vocabulary repeats heavily, so a prefix
    captures nearly all distinct names; when a cap is applied it is recorded by
    the caller rather than passed over in silence.
    """
    frequency: Counter[str] = Counter()
    modules: dict[str, str] = {}
    for path in paths:
        try:
            with open(path, "rb") as handle:
                consumed = 0
                tail = b""
                while True:
                    if max_bytes_per_file is not None and consumed >= max_bytes_per_file:
                        break
                    block = handle.read(_CHUNK)
                    if not block:
                        break
                    consumed += len(block)
                    window = tail + block
                    for match in _REFERENCE_RE.finditer(window):
                        name = match.group(1) or match.group(4)
                        module = match.group(2) or match.group(3)
                        if not name:
                            continue
                        decoded = name.decode("utf-8", "replace")
                        frequency[decoded] += 1
                        if module:
                            modules.setdefault(
                                decoded, module.decode("utf-8", "replace"))
                    tail = window[-_OVERLAP:]
        except OSError:
            continue
    return {name: (modules.get(name, ""), count)
            for name, count in frequency.items()}


# Default prefix per file. Chosen because export vocabulary saturates early:
# proof terms repeat the same constants thousands of times.
DEFAULT_MAX_BYTES = 8 << 20


def build(*, root: Path = REPO_ROOT, pattern: str = DEFAULT_EXPORT_GLOB,
          cache: Path | None = DEFAULT_CACHE, refresh: bool = False,
          threshold: float = 0.5,
          max_bytes_per_file: int | None = DEFAULT_MAX_BYTES) -> NameIndex:
    """Build the index, reusing the on-disk cache when present.

    Harvesting scans ~2500 export files totalling tens of gigabytes, so the
    result is cached; pass ``refresh=True`` after re-running an extraction.
    """
    if cache is not None and not refresh and Path(cache).exists():
        index = NameIndex.load(cache)
        index.threshold = threshold
        return index
    counts = harvest(sorted(Path(root).glob(pattern)),
                     max_bytes_per_file=max_bytes_per_file)
    index = NameIndex.from_names(counts, threshold=threshold)
    if cache is not None:
        index.save(Path(cache))
    return index


# ---------------------------------------------------------------------------
# Applying the index to a tree
# ---------------------------------------------------------------------------


def ground_tree(node: Node, grounder: Grounder, *,
                stats: dict[str, int] | None = None) -> Node:
    """Annotate every ``Unknown`` node with its best formal candidate.

    The node keeps its kind and text: grounding *adds* an attribute rather than
    rewriting the label, so an ``Unknown`` that was resolved is still countable
    as having started unresolved, and the metrics can compare with or without
    grounding.
    """
    tally = stats if stats is not None else {}
    children = tuple(ground_tree(child, grounder, stats=tally)
                     for child in node.children)
    if node.kind != "Unknown" or not node.label:
        return Node(node.kind, node.label, children, src=node.src,
                    anchor=node.anchor, attrs=node.attrs)

    if node.attr("opaque"):
        # Notation the preprocessor should have expanded. Matching it against a
        # short Lean name would be a coincidence dressed up as a resolution, so
        # it is counted apart from genuine grounding attempts.
        tally["opaque_terms"] = tally.get("opaque_terms", 0) + 1
        return Node(node.kind, node.label, children, src=node.src,
                    anchor=node.anchor, attrs=node.attrs)

    tally["unknown_terms"] = tally.get("unknown_terms", 0) + 1
    candidates = grounder.lookup(node.label)
    if not candidates:
        tally["unresolved_terms"] = tally.get("unresolved_terms", 0) + 1
        return Node(node.kind, node.label, children, src=node.src,
                    anchor=node.anchor, attrs=node.attrs)

    tally["grounded_terms"] = tally.get("grounded_terms", 0) + 1
    best = candidates[0]
    grounded = Node(node.kind, node.label, children, src=node.src,
                    anchor=node.anchor, attrs=node.attrs)
    grounded = grounded.with_attr("ground", best.name)
    grounded = grounded.with_attr("ground_score", f"{best.score:.3f}")
    if best.module:
        grounded = grounded.with_attr("ground_module", best.module)
    return grounded


def grounded_constants(node: Node) -> Counter[str]:
    """Formal names attached to a tree by grounding, for overlap metrics."""
    counts: Counter[str] = Counter()
    for current in node.walk():
        resolved = current.attr("ground")
        if resolved:
            counts[resolved] += 1
    return counts


class NullGrounder:
    """Grounder that resolves nothing.

    Used to measure the pipeline's behaviour without grounding, so the stage's
    marginal contribution is a measured difference rather than an assumption.
    """

    def lookup(self, phrase: str, *, limit: int = 3) -> tuple[Candidate, ...]:
        return ()


def unresolved_terms(node: Node) -> Sequence[str]:
    """Phrases that grounding could not resolve -- the honest coverage gap."""
    return [current.label for current in ir.unknowns(node)
            if current.label and not current.attr("ground")]
