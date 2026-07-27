"""Structural comparison: tree edit distance, graph kernels, node alignment.

Where :mod:`nlfl.metrics.rulebased` compares summaries, these metrics compare
shape. Three complementary views, because each fails differently:

*Tree edit distance* (Zhang-Shasha) respects order and nesting exactly, which is
what we want for quantifier structure, but it is quadratic in tree size and a
single extra wrapper node costs a full edit.

*Weisfeiler-Lehman kernels* compare neighbourhood-label histograms of the
dependency graphs. Alignment-free and linear, and they see the re-entrancy a tree
cannot express -- 938 of 949 formal statements in this corpus share at least one
entity across multiple sites.

*Bipartite alignment* is the only one that returns something a human can check:
which natural-language node was matched to which formal node, at what cost.

Zhang-Shasha is implemented here rather than taken from a dependency: it is about
eighty lines, and the trees are small enough after pruning (median 94 nodes) that
the standard algorithm is adequate.

Usage:
    from nlfl.metrics import structural
    structural.compare(nl_tree, fl_tree)
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

from .. import ir, vocab
from ..ir import Node

NAN = float("nan")

# Beyond this size the quadratic edit distance is skipped rather than allowed to
# dominate a corpus run. The cap is reported, never silently applied.
MAX_TED_NODES = 400


# ---------------------------------------------------------------------------
# Node labels for structural comparison
# ---------------------------------------------------------------------------


def structural_label(node: Node) -> str:
    """Label used when comparing shape, ignoring identifier names.

    Variable *names* are excluded so that alpha-equivalent statements compare as
    identical -- otherwise every pair would be penalized for the fact that prose
    and Lean sometimes choose different letters. Name agreement is measured
    separately in :mod:`nlfl.metrics.rulebased`.
    """
    if node.kind in {"Var", "Lit", "Hole", "Unknown", "Truncated"}:
        return node.kind
    if node.kind == "Const":
        # Canonical constants carry meaning; domain-specific ones are compared by
        # name only in the rule-based metrics, so here they collapse to a class.
        return f"Const:{node.label}" if node.label in vocab.BY_NAME else "Const:*"
    if node.kind in ir.BINDER_KINDS:
        # A binder's label is the variable it introduces, and including it would
        # make alpha-equivalent statements compare as different -- penalizing
        # every pair for the fact that prose and Lean pick different letters.
        return node.kind
    if node.label:
        return f"{node.kind}:{vocab.family(node.label)}"
    return node.kind


def named_label(node: Node) -> str:
    """Label that also distinguishes identifiers, for name-sensitive matching."""
    base = structural_label(node)
    if node.kind == "Var" and node.label:
        return f"Var:{node.label}"
    if node.kind in ir.BINDER_KINDS and node.label:
        return f"{node.kind}:{node.label}"
    if node.kind == "Const" and node.label:
        return f"Const:{node.label.rsplit('.', 1)[-1]}"
    return base


# ---------------------------------------------------------------------------
# Zhang-Shasha tree edit distance
# ---------------------------------------------------------------------------


@dataclass
class _Postorder:
    """Postorder flattening with the leftmost-leaf index each node needs."""

    labels: list[str]
    leftmost: list[int]

    @classmethod
    def build(cls, root: Node, label=structural_label) -> "_Postorder":
        labels: list[str] = []
        leftmost: list[int] = []

        def visit(node: Node) -> int:
            # Must return the leftmost *leaf descendant*, not the first child's
            # own index: for any tree deeper than two levels those differ, and
            # using the latter corrupts the forest-distance recurrence.
            first: int | None = None
            for child in node.children:
                child_leftmost = visit(child)
                if first is None:
                    first = child_leftmost
            labels.append(label(node))
            position = len(labels) - 1
            leftmost.append(first if first is not None else position)
            return leftmost[position]

        visit(root)
        return cls(labels, leftmost)

    def __len__(self) -> int:
        return len(self.labels)

    def keyroots(self) -> list[int]:
        """Nodes that are not the leftmost child of their parent, plus the root."""
        seen: dict[int, int] = {}
        for index, left in enumerate(self.leftmost):
            seen[left] = index  # keep the largest index per leftmost leaf
        return sorted(seen.values())


def tree_edit_distance(left: Node, right: Node, *, label=structural_label) -> float:
    """Zhang-Shasha edit distance with unit insert, delete and relabel costs."""
    first = _Postorder.build(left, label)
    second = _Postorder.build(right, label)
    n, m = len(first), len(second)
    if not n or not m:
        return float(max(n, m))

    distance = [[0] * (m + 1) for _ in range(n + 1)]

    for x in first.keyroots():
        for y in second.keyroots():
            lx, ly = first.leftmost[x], second.leftmost[y]
            rows, columns = x - lx + 2, y - ly + 2
            forest = [[0.0] * columns for _ in range(rows)]
            for i in range(1, rows):
                forest[i][0] = forest[i - 1][0] + 1
            for j in range(1, columns):
                forest[0][j] = forest[0][j - 1] + 1
            for i in range(1, rows):
                for j in range(1, columns):
                    source, target = lx + i - 1, ly + j - 1
                    if (first.leftmost[source] == lx
                            and second.leftmost[target] == ly):
                        cost = 0 if first.labels[source] == second.labels[target] else 1
                        forest[i][j] = min(
                            forest[i - 1][j] + 1,
                            forest[i][j - 1] + 1,
                            forest[i - 1][j - 1] + cost,
                        )
                        distance[source + 1][target + 1] = forest[i][j]
                    else:
                        offset_i = first.leftmost[source] - lx
                        offset_j = second.leftmost[target] - ly
                        forest[i][j] = min(
                            forest[i - 1][j] + 1,
                            forest[i][j - 1] + 1,
                            forest[offset_i][offset_j]
                            + distance[source + 1][target + 1],
                        )
    return distance[n][m]


def normalized_tree_edit_distance(left: Node, right: Node, *,
                                  label=structural_label) -> float:
    """Edit distance divided by the summed sizes, so it lands in [0, 1].

    Returns NaN above :data:`MAX_TED_NODES` rather than truncating the trees: a
    distance computed on a silently clipped tree would be a different quantity
    wearing the same name.
    """
    first, second = left.size(), right.size()
    if not first or not second:
        return NAN
    if first > MAX_TED_NODES or second > MAX_TED_NODES:
        return NAN
    return tree_edit_distance(left, right, label=label) / (first + second)


# ---------------------------------------------------------------------------
# Weisfeiler-Lehman graph comparison
# ---------------------------------------------------------------------------


def wl_histogram(graph: nx.DiGraph, *, iterations: int) -> Counter[str]:
    """Multiset of Weisfeiler-Lehman labels up to ``iterations`` refinements.

    ``networkx`` exposes per-node subtree hashes, which is what a kernel needs;
    the whole-graph hash only answers "identical or not" and is useless as a
    similarity.
    """
    if graph.number_of_nodes() == 0:
        return Counter()
    histogram: Counter[str] = Counter()
    for depth in range(1, iterations + 1):
        hashes = nx.weisfeiler_lehman_subgraph_hashes(
            graph, node_attr="wl", iterations=depth)
        for values in hashes.values():
            for value in values:
                histogram[f"{depth}:{value}"] += 1
    return histogram


def wl_similarity(left: nx.DiGraph, right: nx.DiGraph, *,
                  iterations: int = 3) -> float:
    """Cosine similarity of the two WL label histograms.

    Cosine rather than Jaccard because the histograms are heavily skewed by graph
    size, and cosine is scale-invariant.
    """
    first = wl_histogram(left, iterations=iterations)
    second = wl_histogram(right, iterations=iterations)
    if not first or not second:
        return NAN
    shared = set(first) & set(second)
    dot = sum(first[key] * second[key] for key in shared)
    norm = math.sqrt(sum(v * v for v in first.values())) * \
        math.sqrt(sum(v * v for v in second.values()))
    return dot / norm if norm else NAN


def wl_jaccard(left: nx.DiGraph, right: nx.DiGraph, *,
               iterations: int = 3) -> float:
    """Jaccard over WL label *sets*, ignoring multiplicity."""
    first = set(wl_histogram(left, iterations=iterations))
    second = set(wl_histogram(right, iterations=iterations))
    if not first or not second:
        return NAN
    return len(first & second) / len(first | second)


# ---------------------------------------------------------------------------
# Bipartite node alignment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Alignment:
    """An optimal node-to-node matching, and its cost."""

    pairs: tuple[tuple[Node, Node, float], ...]
    cost: float
    normalized_cost: float

    def readable(self, limit: int = 12) -> list[str]:
        """Human-checkable summary, for the triplet-labelling interface."""
        return [
            f"{structural_label(nl)} ~ {structural_label(fl)}  ({cost:.2f})"
            for nl, fl, cost in self.pairs[:limit]
        ]


def _depth_map(node: Node, depth: int = 0,
               out: dict[int, int] | None = None) -> dict[int, int]:
    table = {} if out is None else out
    table[id(node)] = depth
    for child in node.children:
        _depth_map(child, depth + 1, table)
    return table


def _pair_cost(left: Node, right: Node, left_depth: int, right_depth: int) -> float:
    """Cost of matching two nodes: label disagreement plus depth mismatch.

    Depth enters because a quantifier at the top of a statement and one buried
    inside a hypothesis are not the same claim even when they carry the same
    label.
    """
    if structural_label(left) == structural_label(right):
        label_cost = 0.0
    elif left.kind == right.kind:
        label_cost = 0.5
    elif (left.kind in ir.BINDER_KINDS) == (right.kind in ir.BINDER_KINDS):
        label_cost = 0.9
    else:
        label_cost = 1.0
    depth_cost = abs(left_depth - right_depth) / 8.0
    name_bonus = 0.0
    if left.label and left.label == right.label:
        name_bonus = -0.25
    return max(0.0, label_cost + min(depth_cost, 0.5) + name_bonus)


def align(nl: Node, fl: Node, *, max_nodes: int = 250) -> Alignment:
    """Minimum-cost matching between the nodes of two trees.

    Unmatched nodes are charged the maximum unit cost, so a small tree matched
    into a large one does not score well merely by having little to explain.
    """
    left_nodes = list(nl.walk())[:max_nodes]
    right_nodes = list(fl.walk())[:max_nodes]
    if not left_nodes or not right_nodes:
        return Alignment((), NAN, NAN)

    left_depths = _depth_map(nl)
    right_depths = _depth_map(fl)
    matrix = np.empty((len(left_nodes), len(right_nodes)), dtype=float)
    for i, left in enumerate(left_nodes):
        for j, right in enumerate(right_nodes):
            matrix[i, j] = _pair_cost(left, right,
                                      left_depths.get(id(left), 0),
                                      right_depths.get(id(right), 0))

    rows, columns = linear_sum_assignment(matrix)
    pairs = tuple(
        (left_nodes[i], right_nodes[j], float(matrix[i, j]))
        for i, j in zip(rows, columns)
    )
    matched = float(matrix[rows, columns].sum())
    unmatched = abs(len(left_nodes) - len(right_nodes))
    total = matched + unmatched
    denominator = max(len(left_nodes), len(right_nodes))
    return Alignment(pairs, total, total / denominator if denominator else NAN)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def compare(nl: Node, fl: Node) -> dict[str, float]:
    """Every structural feature for one NL/FL pair."""
    nl_graph = ir.dependency_graph(nl)
    fl_graph = ir.dependency_graph(fl)
    nl_named = ir.dependency_graph(nl, label_mode="named")
    fl_named = ir.dependency_graph(fl, label_mode="named")
    alignment = align(nl, fl)

    nl_summary = ir.graph_summary(nl_graph)
    fl_summary = ir.graph_summary(fl_graph)

    def ratio(key: str) -> float:
        first, second = nl_summary.get(key, 0), fl_summary.get(key, 0)
        if not max(first, second):
            return NAN
        return min(first, second) / max(first, second)

    return {
        "struct_ted": normalized_tree_edit_distance(nl, fl),
        "struct_ted_named": normalized_tree_edit_distance(nl, fl, label=named_label),
        "struct_wl_cosine": wl_similarity(nl_graph, fl_graph),
        "struct_wl_jaccard": wl_jaccard(nl_graph, fl_graph),
        "struct_wl_cosine_named": wl_similarity(nl_named, fl_named),
        "struct_align_cost": alignment.normalized_cost,
        "struct_vertex_ratio": ratio("vertices"),
        "struct_edge_ratio": ratio("edges"),
        "struct_reentrancy_ratio": ratio("reentrant"),
        "struct_binder_vertex_ratio": ratio("v_binder"),
        "struct_prop_vertex_ratio": ratio("v_prop"),
        "struct_nl_free_vars": float(nl_summary.get("free_vars", 0)),
        "struct_fl_free_vars": float(fl_summary.get("free_vars", 0)),
    }


FEATURE_NAMES: tuple[str, ...] = tuple(
    compare(Node("Hole"), Node("Hole")).keys()
)
