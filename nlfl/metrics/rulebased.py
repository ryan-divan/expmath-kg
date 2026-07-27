"""Rule-based comparison of a natural-language and a formal tree.

These metrics read the derived views of :mod:`nlfl.ir` rather than the trees
themselves, so each one isolates a single claim about agreement: do the two sides
quantify the same way, in the same order, over the same names, using the same
operators.

The design principle throughout is that a metric must not be able to score well
for the wrong reason. Where a quantity could be inflated by size alone it is
normalized; where direction matters, both directions are reported rather than
averaged. Every function returns plain floats, and NaN means "not applicable to
this pair" rather than zero -- conflating the two would let empty parses look
like perfect disagreement.

Usage:
    from nlfl.metrics import rulebased
    rulebased.compare(nl_tree, fl_tree)
"""

from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache

from .. import ir, vocab
from ..ir import Node

NAN = float("nan")


# ---------------------------------------------------------------------------
# Set and multiset comparison
# ---------------------------------------------------------------------------


def jaccard(left: Counter[str], right: Counter[str]) -> float:
    """Multiset Jaccard: shared mass over total mass."""
    if not left and not right:
        return NAN
    intersection = sum((left & right).values())
    union = sum((left | right).values())
    return intersection / union if union else NAN


def containment(left: Counter[str], right: Counter[str]) -> float:
    """Fraction of ``left``'s mass also present in ``right``.

    Directional on purpose. The natural-language side is usually terser than the
    formal one -- it names "a Hilbert space" where Lean spells out three instance
    constraints -- so NL-in-FL and FL-in-NL carry different information and
    averaging them would destroy exactly the asymmetry we want to measure.
    """
    if not left:
        return NAN
    return sum((left & right).values()) / sum(left.values())


def dice(left: Counter[str], right: Counter[str]) -> float:
    if not left and not right:
        return NAN
    total = sum(left.values()) + sum(right.values())
    return 2 * sum((left & right).values()) / total if total else NAN


# ---------------------------------------------------------------------------
# Ordered comparison
# ---------------------------------------------------------------------------


def levenshtein(left: str, right: str) -> int:
    """Edit distance between two skeleton strings."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, source in enumerate(left, start=1):
        current = [i]
        for j, target in enumerate(right, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (source != target),
            ))
        previous = current
    return previous[-1]


def normalized_edit_similarity(left: str, right: str) -> float:
    """1 - edit distance / longer length, so 1.0 means identical."""
    if not left and not right:
        return NAN
    longest = max(len(left), len(right))
    return 1.0 - levenshtein(left, right) / longest if longest else NAN


def longest_common_subsequence(left: str, right: str) -> int:
    if not left or not right:
        return 0
    previous = [0] * (len(right) + 1)
    for source in left:
        current = [0]
        for j, target in enumerate(right, start=1):
            if source == target:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[j - 1]))
        previous = current
    return previous[-1]


# ---------------------------------------------------------------------------
# Quantifier structure
# ---------------------------------------------------------------------------


def quantifier_profile_distance(left: Node, right: Node) -> float:
    """L1 distance between quantifier counts, normalized by total mass.

    0.0 means the two sides use exactly the same quantifiers and connectives in
    the same numbers; 1.0 means they share none.
    """
    first = ir.quantifier_profile(left)
    second = ir.quantifier_profile(right)
    total = sum(first.values()) + sum(second.values())
    if not total:
        return NAN
    difference = sum((first - second).values()) + sum((second - first).values())
    return difference / total


def alternation_agreement(left: Node, right: Node) -> float:
    """Similarity of the two prenex quantifier signatures.

    Swapping ``∀∃`` for ``∃∀`` changes the theorem, so this compares the leading
    binder chain as an ordered string rather than as a bag.
    """
    return normalized_edit_similarity(ir.prenex(left), ir.prenex(right))


def skeleton_agreement(left: Node, right: Node) -> float:
    """Similarity of the full ordered quantifier/connective skeletons."""
    return normalized_edit_similarity(ir.skeleton(left), ir.skeleton(right))


def skeleton_subsequence_ratio(left: Node, right: Node) -> float:
    """How much of the shorter skeleton appears in order within the longer.

    More forgiving than edit similarity: the formal side often carries extra
    structure (typeclass conjunctions) that the prose never mentions, and this
    asks whether the prose's structure is at least *present* in the formal one.
    """
    first = ir.skeleton(left)
    second = ir.skeleton(right)
    if not first or not second:
        return NAN
    shortest = min(len(first), len(second))
    return longest_common_subsequence(first, second) / shortest


def binder_count_ratio(left: Node, right: Node) -> float:
    """Ratio of binder counts, smaller over larger, so it stays in [0, 1]."""
    first = sum(1 for n in left.walk() if n.kind in ir.BINDER_KINDS)
    second = sum(1 for n in right.walk() if n.kind in ir.BINDER_KINDS)
    if not first and not second:
        return NAN
    if not max(first, second):
        return NAN
    return min(first, second) / max(first, second)


# ---------------------------------------------------------------------------
# Names and symbols
# ---------------------------------------------------------------------------


def variable_overlap(left: Node, right: Node) -> float:
    """Jaccard over variable names appearing on both sides.

    This is informative because blueprint authors reuse their Lean names: the
    Komlós lemma writes $E$, $x$, $M$, $n$ in prose and ``E``, ``x``, ``M``, ``n``
    in Lean. The LaTeX side folds ``\\gamma`` to ``γ`` first (see
    :mod:`nlfl.nl.mathlex`), so the comparison is not defeated by spelling.
    """
    return jaccard(ir.variables(left), ir.variables(right))


def symbol_metrics(left: Node, right: Node, *, coarse: bool) -> dict[str, float]:
    """Jaccard and both containments over canonical symbols."""
    first = ir.symbols(left, coarse=coarse)
    second = ir.symbols(right, coarse=coarse)
    suffix = "_coarse" if coarse else ""
    return {
        f"symbol_jaccard{suffix}": jaccard(first, second),
        f"symbol_dice{suffix}": dice(first, second),
        f"symbol_c_nl_to_fl{suffix}": containment(first, second),
        f"symbol_c_fl_to_nl{suffix}": containment(second, first),
    }


def relation_agreement(left: Node, right: Node) -> float:
    """Jaccard restricted to relations, the load-bearing symbols of a claim."""
    def relations(node: Node) -> Counter[str]:
        return Counter(n.label for n in node.walk()
                       if n.kind == "Rel" and n.label)
    return jaccard(relations(left), relations(right))


def constant_agreement(left: Node, right: Node) -> float:
    """Jaccard over domain-specific constants, by short name.

    Compared on the final dotted component so a blueprint's ``Tendsto`` matches
    Lean's ``Filter.Tendsto``.
    """
    def constants(node: Node) -> Counter[str]:
        return Counter(n.label.rsplit(".", 1)[-1] for n in node.walk()
                       if n.kind == "Const" and n.label
                       and n.label not in vocab.BY_NAME)
    return jaccard(constants(left), constants(right))


def lexical_tokens(node: Node) -> Counter[str]:
    """Content-word tokens of a tree, in one normalized space for both languages.

    ``normalize_identifier`` camel-splits and lowercases, so the formal side's
    ``InnerProductSpace`` becomes ``{inner, product, space}`` and the prose side's
    "inner product space" becomes the same set. That shared space is what lets
    domain vocabulary be compared at all: the canonical table deliberately covers
    only logical and arithmetic symbols, so every Mathlib name and every English
    mathematical noun would otherwise never meet.

    English inflection is stripped crudely because the formal side is uninflected;
    the same normalization the grounding index uses.
    """
    # A fresh Counter per call: the cached core below must never hand out a
    # mutable object a caller could alter.
    return Counter(dict(_lexical_tokens(node)))


@lru_cache(maxsize=1 << 14)
def _lexical_tokens(node: Node) -> tuple[tuple[str, int], ...]:
    """Cached core of :func:`lexical_tokens`, keyed on the (hashable) tree."""
    from ..ground.nameindex import index_tokens, phrase_tokens

    counts: Counter[str] = Counter()
    for current in node.walk():
        if current.kind in {"Const", "TypeClass"} and current.label:
            if current.label in vocab.BY_NAME:
                continue  # canonical symbols are compared by the symbol metrics
            for token in index_tokens(current.label):
                counts[token] += 1
        elif current.kind == "Unknown" and current.label:
            if current.attr("opaque"):
                continue  # unexpanded notation carries no comparable content
            for token in phrase_tokens(current.label):
                counts[token] += 1
    return tuple(sorted(counts.items()))


def lexical_metrics(nl: Node, fl: Node) -> dict[str, float]:
    """Overlap of domain vocabulary between the two sides.

    Included because its absence was measurable: without it the tree comparison
    scored *below* plain subword overlap against hard negatives, since the
    skeleton alone cannot tell two lemmas from the same module apart.
    """
    first = lexical_tokens(nl)
    second = lexical_tokens(fl)
    return {
        "lex_jaccard": jaccard(first, second),
        "lex_dice": dice(first, second),
        "lex_c_nl_to_fl": containment(first, second),
        "lex_c_fl_to_nl": containment(second, first),
        "lex_nl_size": float(len(first)),
        "lex_fl_size": float(len(second)),
    }


def grounded_agreement(nl: Node, fl: Node) -> float:
    """Overlap between grounded NL terms and the formal side's constants.

    Isolates what the grounding stage contributes: if this is uninformative, the
    name index is not bridging the two languages and should be replaced.
    """
    grounded: Counter[str] = Counter()
    for node in nl.walk():
        resolved = node.attr("ground")
        if resolved:
            grounded[resolved.rsplit(".", 1)[-1]] += 1
    formal: Counter[str] = Counter()
    for node in fl.walk():
        if node.kind in {"Const", "TypeClass"} and node.label:
            formal[node.label.rsplit(".", 1)[-1]] += 1
    return containment(grounded, formal)


def typeclass_agreement(nl: Node, fl: Node) -> float:
    """Do the two sides constrain their carriers the same way?

    The formal side states "let E be a Hilbert space" as instance binders; the
    prose states it as a predicate noun phrase. This compares the grounded form
    of the latter against the former.
    """
    def classes(node: Node) -> Counter[str]:
        counts: Counter[str] = Counter()
        for current in node.walk():
            if current.kind != "TypeClass":
                continue
            if current.label:
                counts[current.label.rsplit(".", 1)[-1]] += 1
            for child in current.children:
                resolved = child.attr("ground")
                if resolved:
                    counts[resolved.rsplit(".", 1)[-1]] += 1
        return counts
    return jaccard(classes(nl), classes(fl))


# ---------------------------------------------------------------------------
# Size and coverage
# ---------------------------------------------------------------------------


def size_log_ratio(left: Node, right: Node) -> float:
    """Log ratio of tree sizes: 0.0 when equal, signed by which is larger.

    Logged because raw ratios are wildly skewed -- an elaborated Lean tree can be
    an order of magnitude larger than the prose that describes it.
    """
    first, second = left.size(), right.size()
    if not first or not second:
        return NAN
    return math.log(first / second)


def unknown_fraction(node: Node) -> float:
    """Share of nodes the parsers could not canonicalize.

    Reported as a feature, not hidden: a pair where one side barely parsed should
    be identifiable as such rather than silently scoring as disagreement.
    """
    coverage = ir.coverage(node)
    return coverage["unknown"] / coverage["nodes"] if coverage["nodes"] else NAN


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def compare(nl: Node, fl: Node) -> dict[str, float]:
    """Every rule-based feature for one NL/FL pair.

    Keys are stable and prefixed by family so the feature manifest can group
    them: ``quant_`` for quantifier structure, ``symbol_`` for vocabulary,
    ``name_`` for identifiers, ``size_``/``cov_`` for shape and coverage.
    """
    features: dict[str, float] = {
        "quant_profile_distance": quantifier_profile_distance(nl, fl),
        "quant_alternation_agreement": alternation_agreement(nl, fl),
        "quant_skeleton_agreement": skeleton_agreement(nl, fl),
        "quant_skeleton_subsequence": skeleton_subsequence_ratio(nl, fl),
        "quant_binder_ratio": binder_count_ratio(nl, fl),
        "name_variable_overlap": variable_overlap(nl, fl),
        "name_constant_agreement": constant_agreement(nl, fl),
        "name_grounded_agreement": grounded_agreement(nl, fl),
        "name_typeclass_agreement": typeclass_agreement(nl, fl),
        "symbol_relation_agreement": relation_agreement(nl, fl),
        "size_log_ratio": size_log_ratio(nl, fl),
        "cov_nl_unknown": unknown_fraction(nl),
        "cov_fl_unknown": unknown_fraction(fl),
    }
    features.update(symbol_metrics(nl, fl, coarse=False))
    features.update(symbol_metrics(nl, fl, coarse=True))
    features.update(lexical_metrics(nl, fl))
    return features


FEATURE_NAMES: tuple[str, ...] = tuple(
    compare(Node("Hole"), Node("Hole")).keys()
)
