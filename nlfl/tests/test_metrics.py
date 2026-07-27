"""Tests for the comparison metrics and the evaluation scoring."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections import Counter

from nlfl import eval as evaluation
from nlfl import ir, pipeline
from nlfl.ir import Node as N
from nlfl.metrics import rulebased, structural


def forall_exists() -> N:
    return N("Forall", "x", (N("Const", "Nat"),
             N("Exists", "y", (N("Const", "Nat"),
               N("Rel", "Le", (N("Var", "x"), N("Var", "y")))))))


def exists_forall() -> N:
    return N("Exists", "y", (N("Const", "Nat"),
             N("Forall", "x", (N("Const", "Nat"),
               N("Rel", "Le", (N("Var", "x"), N("Var", "y")))))))


class SetComparisonTest(unittest.TestCase):
    def test_containment_is_directional(self):
        # The NL side is terser than the formal one, so averaging the two
        # directions would destroy the asymmetry we want to measure.
        from collections import Counter

        small, large = Counter("ab"), Counter("abcd")
        self.assertEqual(rulebased.containment(small, large), 1.0)
        self.assertEqual(rulebased.containment(large, small), 0.5)

    def test_empty_input_is_not_applicable_rather_than_zero(self):
        from collections import Counter

        self.assertTrue(math.isnan(rulebased.jaccard(Counter(), Counter())))
        self.assertTrue(math.isnan(rulebased.containment(Counter(), Counter("a"))))

    def test_jaccard_respects_multiplicity(self):
        from collections import Counter

        self.assertLess(rulebased.jaccard(Counter("aab"), Counter("ab")), 1.0)


class OrderedComparisonTest(unittest.TestCase):
    def test_edit_distance_matches_known_values(self):
        self.assertEqual(rulebased.levenshtein("kitten", "sitting"), 3)
        self.assertEqual(rulebased.levenshtein("", "abc"), 3)
        self.assertEqual(rulebased.levenshtein("abc", "abc"), 0)

    def test_quantifier_alternation_is_order_sensitive(self):
        # Swapping the quantifiers changes the theorem, so the metric must see it.
        self.assertLess(
            rulebased.alternation_agreement(forall_exists(), exists_forall()), 1.0)
        self.assertEqual(
            rulebased.alternation_agreement(forall_exists(), forall_exists()), 1.0)

    def test_profile_distance_ignores_order_by_design(self):
        # The bag-of-quantifiers view is deliberately order-blind; alternation is
        # what carries order, so the two together separate the cases.
        self.assertEqual(
            rulebased.quantifier_profile_distance(forall_exists(), exists_forall()),
            0.0)


class RuleBasedComparisonTest(unittest.TestCase):
    def test_identical_trees_score_at_the_optimum(self):
        features = rulebased.compare(forall_exists(), forall_exists())
        self.assertEqual(features["quant_skeleton_agreement"], 1.0)
        self.assertEqual(features["quant_profile_distance"], 0.0)
        self.assertEqual(features["symbol_jaccard"], 1.0)
        self.assertEqual(features["size_log_ratio"], 0.0)

    def test_unrelated_trees_score_poorly(self):
        other = N("And", "", (N("Var", "p"), N("Var", "q")))
        features = rulebased.compare(forall_exists(), other)
        self.assertLess(features["symbol_jaccard"], 0.3)

    def test_coarse_symbols_let_arrow_match_implication(self):
        arrow = N("Op", "Arrow", (N("Var", "p"), N("Var", "q")))
        implies = N("Implies", "", (N("Var", "p"), N("Var", "q")))
        fine = rulebased.symbol_metrics(implies, arrow, coarse=False)
        coarse = rulebased.symbol_metrics(implies, arrow, coarse=True)
        self.assertGreater(coarse["symbol_jaccard_coarse"],
                           fine["symbol_jaccard"])

    def test_every_declared_feature_is_produced(self):
        features = rulebased.compare(forall_exists(), exists_forall())
        self.assertEqual(set(features), set(rulebased.FEATURE_NAMES))


class TreeEditDistanceTest(unittest.TestCase):
    def test_known_small_distances(self):
        a = N("And", "", (N("Var", "x"), N("Var", "y")))
        self.assertEqual(structural.tree_edit_distance(a, a), 0)
        relabelled = N("Or", "", (N("Var", "x"), N("Var", "y")))
        self.assertEqual(structural.tree_edit_distance(a, relabelled), 1)
        shortened = N("And", "", (N("Var", "x"),))
        self.assertEqual(structural.tree_edit_distance(a, shortened), 1)
        self.assertEqual(structural.tree_edit_distance(N("Var", "x"), a), 2)

    def test_leftmost_leaf_is_the_descendant_not_the_child(self):
        # Regression: using the first child's own postorder index instead of its
        # leftmost leaf corrupts the forest-distance recurrence on any tree
        # deeper than two levels.
        deep = N("And", "", (N("And", "", (N("Var", "a"), N("Var", "b"))),
                             N("Var", "c")))
        order = structural._Postorder.build(deep)
        self.assertEqual(order.leftmost[-1], 0)
        self.assertEqual(structural.tree_edit_distance(deep, deep), 0)

    def test_distance_is_a_metric_on_random_trees(self):
        def random_tree(depth: int = 0) -> N:
            if depth > 2 or random.random() < 0.35:
                return N(random.choice(["Var", "Lit"]), random.choice("xyz"))
            kind = random.choice(["And", "Or", "Implies", "Forall"])
            return N(kind, "v" if kind == "Forall" else "",
                     tuple(random_tree(depth + 1)
                           for _ in range(random.randint(1, 3))))

        random.seed(11)
        trees = [random_tree() for _ in range(10)]
        for tree in trees:
            self.assertEqual(structural.tree_edit_distance(tree, tree), 0)
        for left, right in itertools.combinations(trees, 2):
            self.assertEqual(structural.tree_edit_distance(left, right),
                             structural.tree_edit_distance(right, left))
        for a, b, c in itertools.combinations(trees, 3):
            self.assertLessEqual(
                structural.tree_edit_distance(a, c),
                structural.tree_edit_distance(a, b)
                + structural.tree_edit_distance(b, c) + 1e-9)

    def test_oversized_trees_report_not_applicable_rather_than_truncating(self):
        # A distance computed on a silently clipped tree would be a different
        # quantity wearing the same name.
        big = N("Var", "x")
        for _ in range(structural.MAX_TED_NODES + 5):
            big = N("And", "", (big, N("Var", "y")))
        self.assertTrue(math.isnan(
            structural.normalized_tree_edit_distance(big, big)))


class StructuralComparisonTest(unittest.TestCase):
    def test_alpha_equivalent_trees_are_structurally_identical(self):
        left = N("Forall", "x", (N("Const", "Nat"), N("Var", "x")))
        right = N("Forall", "y", (N("Const", "Nat"), N("Var", "y")))
        self.assertEqual(structural.normalized_tree_edit_distance(left, right), 0.0)

    def test_named_labels_do_distinguish_renaming(self):
        left = N("Forall", "x", (N("Const", "Nat"), N("Var", "x")))
        right = N("Forall", "y", (N("Const", "Nat"), N("Var", "y")))
        self.assertGreater(
            structural.normalized_tree_edit_distance(
                left, right, label=structural.named_label), 0.0)

    def test_wl_similarity_is_one_for_identical_graphs(self):
        graph = ir.dependency_graph(forall_exists())
        self.assertAlmostEqual(structural.wl_similarity(graph, graph), 1.0, places=6)

    def test_wl_similarity_falls_for_different_graphs(self):
        first = ir.dependency_graph(forall_exists())
        second = ir.dependency_graph(N("And", "", (N("Var", "p"), N("Var", "q"))))
        self.assertLess(structural.wl_similarity(first, second), 0.9)

    def test_non_ascii_identifiers_do_not_break_hashing(self):
        # networkx hashes labels as ASCII and this corpus is full of Greek.
        tree = N("Forall", "λ", (N("Const", "Real"), N("Var", "λ")))
        graph = ir.dependency_graph(tree, label_mode="named")
        self.assertAlmostEqual(structural.wl_similarity(graph, graph), 1.0, places=6)

    def test_alignment_is_reported_in_human_checkable_form(self):
        alignment = structural.align(forall_exists(), forall_exists())
        self.assertEqual(alignment.normalized_cost, 0.0)
        self.assertTrue(alignment.readable())

    def test_alignment_charges_for_unmatched_nodes(self):
        small = N("Var", "x")
        cost = structural.align(small, forall_exists()).normalized_cost
        self.assertGreater(cost, 0.0)

    def test_every_declared_structural_feature_is_produced(self):
        features = structural.compare(forall_exists(), exists_forall())
        self.assertEqual(set(features), set(structural.FEATURE_NAMES))


class LexicalMetricTest(unittest.TestCase):
    def test_both_languages_reach_one_token_space(self):
        # `InnerProductSpace` and "inner product space" must meet, since the
        # canonical table deliberately covers only logical and arithmetic symbols
        # and every Mathlib name would otherwise never be compared at all.
        formal = N("TypeClass", "InnerProductSpace")
        prose = N("Unknown", "inner product space")
        self.assertEqual(set(rulebased.lexical_tokens(formal)),
                         set(rulebased.lexical_tokens(prose)))

    def test_canonical_symbols_are_left_to_the_symbol_metrics(self):
        # Counting `Nat` in both places would double-count what symbol_jaccard
        # already measures.
        self.assertEqual(rulebased.lexical_tokens(N("Const", "Nat")), Counter())

    def test_opaque_notation_contributes_nothing(self):
        opaque = N("Unknown", "fT", attrs=(("opaque", "user_macro"),))
        self.assertEqual(rulebased.lexical_tokens(opaque), Counter())

    def test_matching_vocabulary_scores_above_unrelated_vocabulary(self):
        formal = N("And", "", (N("Const", "CompleteSpace"),
                               N("TypeClass", "InnerProductSpace")))
        related = N("Group", "terms", (N("Unknown", "complete"),
                                       N("Unknown", "inner product space")))
        unrelated = N("Group", "terms", (N("Unknown", "elliptic"),
                                         N("Unknown", "curve")))
        self.assertGreater(rulebased.lexical_metrics(related, formal)["lex_jaccard"],
                           rulebased.lexical_metrics(unrelated, formal)["lex_jaccard"])


class AucTest(unittest.TestCase):
    def test_perfect_separation_is_one(self):
        self.assertEqual(evaluation.auc([3, 4, 5], [0, 1, 2]), 1.0)

    def test_reversed_separation_is_zero(self):
        self.assertEqual(evaluation.auc([0, 1, 2], [3, 4, 5]), 0.0)

    def test_identical_distributions_are_chance(self):
        self.assertEqual(evaluation.auc([1, 2, 3], [1, 2, 3]), 0.5)

    def test_ties_count_as_half(self):
        self.assertEqual(evaluation.auc([1, 1], [1, 1]), 0.5)

    def test_nan_values_are_excluded_not_treated_as_zero(self):
        nan = float("nan")
        self.assertEqual(evaluation.auc([3, nan, 4], [0, 1]), 1.0)

    def test_no_usable_values_is_not_applicable(self):
        self.assertTrue(math.isnan(evaluation.auc([], [1, 2])))

    def test_direction_is_reported_rather_than_hidden(self):
        # Reporting max(auc, 1-auc) would conceal a feature that works with its
        # sign flipped, which is a real finding.
        score = evaluation.score_features(
            [{"label": "positive", "f": 0.0}, {"label": "positive", "f": 0.1},
             {"label": "hard_negative", "f": 1.0},
             {"label": "hard_negative", "f": 0.9}],
            feature_names=["f"], negative_label="hard_negative")[0]
        self.assertEqual(score.auc, 0.0)
        self.assertEqual(score.discrimination, 0.5)


class NegativeConstructionTest(unittest.TestCase):
    def _pair(self, nl_id, fl_id, module, database):
        return {
            "natural_language_entity": {"properties": {"id": nl_id, "content": "x"}},
            "formal_language_entity": {"properties": {"id": fl_id, "module": module,
                                                      "name": fl_id}},
            "source_database": database,
        }

    def test_hard_negatives_come_from_the_same_module(self):
        pairs = [self._pair("nl1", "fl1", "M", "db"),
                 self._pair("nl2", "fl2", "M", "db")]
        negatives = evaluation.build_negatives(pairs, easy_per_positive=0)
        self.assertTrue(negatives)
        for negative in negatives:
            self.assertEqual(negative["label"], "hard_negative")
            self.assertEqual(
                negative["formal_language_entity"]["properties"]["module"], "M")

    def test_true_pairs_are_never_emitted_as_negatives(self):
        # Several declarations legitimately formalize one lemma; counting such a
        # pair as a negative would understate every metric.
        pairs = [self._pair("nl1", "fl1", "M", "db"),
                 self._pair("nl1", "fl2", "M", "db")]
        self.assertEqual(evaluation.build_negatives(pairs), [])

    def test_easy_negatives_cross_databases(self):
        pairs = [self._pair("nl1", "fl1", "M", "db1"),
                 self._pair("nl2", "fl2", "N", "db2")]
        negatives = evaluation.build_negatives(pairs, hard_per_positive=0)
        self.assertTrue(negatives)
        for negative in negatives:
            self.assertEqual(negative["label"], "easy_negative")

    def test_construction_is_deterministic_for_a_seed(self):
        pairs = [self._pair(f"nl{i}", f"fl{i}", "M", "db") for i in range(6)]
        first = evaluation.build_negatives(pairs, seed=3)
        second = evaluation.build_negatives(pairs, seed=3)
        self.assertEqual([n["formalizes_edge"]["id"] for n in first],
                         [n["formalizes_edge"]["id"] for n in second])


class ComplementarityTest(unittest.TestCase):
    def _rows(self, n=40):
        # Baseline separates weakly; the tree feature separates on a different
        # axis, so together they must beat the baseline alone.
        rows = []
        for i in range(n):
            rows.append({"label": "positive", "nl_id": f"s{i}",
                         "base_jaccard_text": 0.5 + (i % 2) * 0.1,
                         "t": 0.9 - (i % 3) * 0.05})
            rows.append({"label": "hard_negative", "nl_id": f"s{i}",
                         "base_jaccard_text": 0.45 + (i % 2) * 0.1,
                         "t": 0.1 + (i % 3) * 0.05})
        return rows

    def test_reports_baseline_tree_and_combined(self):
        stats = evaluation.complementarity(
            self._rows(), tree_names=["t"],
            baseline_names=["base_jaccard_text"], folds=4)
        for key in ("baseline_auc", "tree_auc", "combined_auc", "tree_gain"):
            self.assertIn(key, stats)
        self.assertGreater(stats["tree_auc"], stats["baseline_auc"])

    def test_folds_are_grouped_by_statement(self):
        # One statement contributes a positive and its negatives with identical NL
        # text, so ungrouped folds would leak and inflate every score.
        rows = self._rows()
        stats = evaluation.complementarity(
            rows, tree_names=["t"], baseline_names=["base_jaccard_text"], folds=4)
        self.assertEqual(stats["n_positive"], stats["n_negative"])


class RelativeFeatureTest(unittest.TestCase):
    def test_rank_and_z_are_computed_within_a_statement_group(self):
        # A formalization is judged against the alternatives for the same
        # statement, not against the corpus at large.
        rows = [
            {"nl_id": "a", "struct_ted": 0.1},
            {"nl_id": "a", "struct_ted": 0.9},
            {"nl_id": "b", "struct_ted": 0.5},
        ]
        output = pipeline.relative_features(rows, names=["struct_ted"])
        self.assertEqual(output[0]["rel_rank__struct_ted"], 0.0)
        self.assertEqual(output[1]["rel_rank__struct_ted"], 1.0)
        # A singleton group has nothing to compare against.
        self.assertTrue(math.isnan(output[2]["rel_rank__struct_ted"]))

    def test_manifest_lists_every_emitted_feature(self):
        manifest = pipeline.manifest()
        listed = set()
        for members in manifest["blocks"].values():
            listed.update(members)
        for name in pipeline.FEATURE_NAMES:
            self.assertIn(name, listed, name)


if __name__ == "__main__":
    unittest.main()
