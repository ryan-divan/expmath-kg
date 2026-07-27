"""Tests for the shared IR and its derived views."""

from __future__ import annotations

import unittest

import networkx as nx

from nlfl import ir
from nlfl.ir import IRError, Node as N


def bounded_sequence_tree() -> N:
    """The FL shape of "let E be a Hilbert space, x a bounded sequence in E".

    Mirrors ``komlos_convex_weights``: an instance constraint on E plus the
    unfolded boundedness predicate. ``x`` and ``n`` are each used more than once,
    which is what the dependency graph must represent as sharing.
    """
    inner = N("And", "", (
        N("Rel", "Le", (N("Op", "Norm", (N("Var", "x"), N("Var", "n"))), N("Var", "M"))),
        N("Rel", "Le", (N("Var", "n"), N("Op", "Norm", (N("Var", "x"), N("Var", "n"))))),
    ))
    return N("Forall", "E", (
        N("Const", "Type"),
        N("And", "", (
            N("TypeClass", "InnerProductSpace", (N("Var", "E"),)),
            N("Forall", "x", (
                N("Var", "E"),
                N("Exists", "M", (
                    N("Const", "Real"),
                    N("Forall", "n", (N("Const", "Nat"), inner)),
                )),
            )),
        )),
    ), src="fl:telescope")


class NodeContractTest(unittest.TestCase):
    def test_unknown_kind_fails_loudly(self):
        # Silently accepting a bad kind would let it disappear from every
        # downstream metric.
        with self.assertRaises(IRError):
            N("Quantifier")

    def test_unknown_source_fails_loudly(self):
        with self.assertRaises(IRError):
            N("Var", "x", src="fl:guessed")

    def test_nodes_are_hashable_so_subtrees_can_be_memoized(self):
        node = N("Rel", "Le", (N("Var", "x"), N("Var", "y")))
        self.assertEqual(len({node, node}), 1)

    def test_attrs_round_trip_without_losing_hashability(self):
        node = N("Unknown", "bounded").with_attr("ground", "Bornology.IsBounded")
        self.assertEqual(node.attr("ground"), "Bornology.IsBounded")
        self.assertEqual(node.attr("missing", "fallback"), "fallback")
        hash(node)

    def test_with_attr_replaces_rather_than_duplicates(self):
        node = N("Unknown", "x").with_attr("k", "1").with_attr("k", "2")
        self.assertEqual(node.attr("k"), "2")
        self.assertEqual(len(node.attrs), 1)


class SkeletonTest(unittest.TestCase):
    def test_skeleton_records_quantifiers_and_connectives_in_order(self):
        self.assertEqual(ir.skeleton(bounded_sequence_tree()), "∀∧∀∃∀∧")

    def test_skeleton_order_distinguishes_quantifier_alternation(self):
        # Swapping forall/exists changes the theorem, so the skeleton must differ.
        forall_exists = N("Forall", "x", (N("Const", "Nat"),
                                          N("Exists", "y", (N("Const", "Nat"), N("Var", "x")))))
        exists_forall = N("Exists", "y", (N("Const", "Nat"),
                                          N("Forall", "x", (N("Const", "Nat"), N("Var", "x")))))
        self.assertNotEqual(ir.skeleton(forall_exists), ir.skeleton(exists_forall))

    def test_prenex_stops_at_the_first_non_binder(self):
        self.assertEqual(ir.prenex(bounded_sequence_tree()), "∀")

    def test_prenex_follows_a_full_binder_chain(self):
        chain = N("Forall", "a", (N("Const", "Nat"),
                  N("Exists", "b", (N("Const", "Nat"),
                    N("Forall", "c", (N("Const", "Nat"), N("Var", "a")))))))
        self.assertEqual(ir.prenex(chain), "∀∃∀")

    def test_quantifier_profile_counts_but_discards_order(self):
        profile = ir.quantifier_profile(bounded_sequence_tree())
        self.assertEqual(profile["Forall"], 3)
        self.assertEqual(profile["Exists"], 1)
        self.assertEqual(profile["And"], 2)


class MultisetViewTest(unittest.TestCase):
    def test_symbols_collects_relations_operators_and_constants(self):
        counts = ir.symbols(bounded_sequence_tree())
        self.assertEqual(counts["Le"], 2)
        self.assertEqual(counts["Norm"], 2)
        self.assertEqual(counts["Nat"], 1)

    def test_coarse_symbols_merge_arrow_into_implies(self):
        # The Lean function arrow is a term-level operator, not an IR connective,
        # because a function type is not an implication. Coarse comparison is
        # what lets it match English "if ... then".
        self.assertEqual(ir.symbols(N("Op", "Arrow", ()))["Arrow"], 1)
        self.assertEqual(ir.symbols(N("Op", "Arrow", ()), coarse=True)["Implies"], 1)

    def test_variables_counts_binders_and_occurrences(self):
        counts = ir.variables(bounded_sequence_tree())
        self.assertEqual(counts["x"], 3)   # one binder + two uses
        self.assertEqual(counts["n"], 4)   # one binder + three uses
        self.assertEqual(counts["E"], 3)   # binder, the constraint, and x's domain

    def test_unknowns_are_reported_as_the_grounding_work_list(self):
        tree = N("And", "", (N("Unknown", "uniformly integrable"), N("Var", "f")))
        self.assertEqual(len(ir.unknowns(tree)), 1)
        self.assertEqual(ir.coverage(tree)["unknown"], 1)


class DependencyGraphTest(unittest.TestCase):
    def setUp(self):
        self.tree = bounded_sequence_tree()
        self.graph = ir.dependency_graph(self.tree)

    def test_projection_is_a_dag(self):
        self.assertTrue(nx.is_directed_acyclic_graph(self.graph))

    def test_projection_is_a_graph_not_a_tree(self):
        # A tree on n vertices has exactly n-1 edges; re-entrancy exceeds that.
        vertices = self.graph.number_of_nodes()
        self.assertGreater(self.graph.number_of_edges(), vertices - 1)

    def test_repeated_variable_use_shares_one_vertex(self):
        # This is the whole point of projecting rather than comparing parse trees.
        summary = ir.graph_summary(self.graph)
        self.assertEqual(summary["reentrant"], 2)  # x and n

    def test_variable_vertices_are_not_duplicated_per_occurrence(self):
        names = [d.get("name") for _, d in self.graph.nodes(data=True)
                 if d.get("ntype") == "var"]
        self.assertEqual(sorted(names), ["E", "M", "n", "x"])

    def test_binder_domains_attach_to_their_own_binder(self):
        # Regression: domains used to attach to a distant ancestor proposition,
        # which made Real look like an operand of an enclosing conjunction.
        for vid, data in self.graph.nodes(data=True):
            if data.get("symbol") == "Real":
                targets = [b for _, b in self.graph.out_edges(vid)]
                self.assertTrue(targets)
                for target in targets:
                    self.assertEqual(self.graph.nodes[target]["ntype"], "binder")
                    self.assertEqual(self.graph.nodes[target]["quant"], "Exists")

    def test_typeclass_constrains_the_variable_it_mentions(self):
        # "[InnerProductSpace E]" is how the FL side says "E is a Hilbert space".
        # The edge runs variable -> constraint so that entity vertices are always
        # edge sources; mixing orientations makes the projection cyclic.
        edges = [(a, b) for a, b, e in self.graph.edges(data="etype")
                 if e == "constrained_by"]
        self.assertEqual(len(edges), 1)
        source, target = edges[0]
        self.assertEqual(self.graph.nodes[source]["name"], "E")
        self.assertEqual(self.graph.nodes[target]["symbol"], "InnerProductSpace")

    def test_every_edge_has_a_declared_type(self):
        for _, _, etype in self.graph.edges(data="etype"):
            self.assertIn(etype, ir.EDGE_TYPES)

    def test_unbound_variables_are_counted_not_hidden(self):
        # 58% of Lean statements in the corpus reference section variables, so
        # free variables must be visible in the summary.
        loose = N("Rel", "Le", (N("Var", "Omega"), N("Var", "Omega")))
        summary = ir.graph_summary(ir.dependency_graph(loose))
        self.assertEqual(summary["free_vars"], 1)
        self.assertEqual(summary["reentrant"], 1)

    def test_label_modes_produce_different_wl_hashes(self):
        structural = nx.weisfeiler_lehman_graph_hash(
            ir.dependency_graph(self.tree, label_mode="structural"),
            node_attr="wl", iterations=2)
        named = nx.weisfeiler_lehman_graph_hash(
            ir.dependency_graph(self.tree, label_mode="named"),
            node_attr="wl", iterations=2)
        self.assertNotEqual(structural, named)

    def test_structural_hash_ignores_variable_renaming(self):
        # Alpha-equivalent statements must be structurally identical, otherwise
        # every NL/FL pair would be penalised for naming.
        renamed = N("Forall", "y", (N("Const", "Nat"),
                    N("Rel", "Le", (N("Var", "y"), N("Var", "y")))))
        original = N("Forall", "x", (N("Const", "Nat"),
                     N("Rel", "Le", (N("Var", "x"), N("Var", "x")))))
        left = nx.weisfeiler_lehman_graph_hash(
            ir.dependency_graph(original, label_mode="structural"),
            node_attr="wl", iterations=2)
        right = nx.weisfeiler_lehman_graph_hash(
            ir.dependency_graph(renamed, label_mode="structural"),
            node_attr="wl", iterations=2)
        self.assertEqual(left, right)

    def test_invalid_label_mode_fails_loudly(self):
        with self.assertRaises(IRError):
            ir.dependency_graph(self.tree, label_mode="semantic")


if __name__ == "__main__":
    unittest.main()
