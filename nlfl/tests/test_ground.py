"""Tests for name-index grounding."""

from __future__ import annotations

import unittest

from nlfl import ir
from nlfl.ground import nameindex
from nlfl.ir import Node as N


def small_index() -> nameindex.NameIndex:
    counts = {
        "MeasureTheory.UniformIntegrable": ("Mathlib.MeasureTheory", 247),
        "InnerProductSpace": ("Mathlib.Analysis.InnerProductSpace.Defs", 90),
        "CompleteSpace": ("Mathlib.Topology.UniformSpace", 400),
        "Measurable": ("Mathlib.MeasureTheory", 9350),
        "Bornology.IsBounded": ("Mathlib.Order.Bounded", 30),
        "MeasureTheory.Martingale": ("Mathlib.Probability", 232),
        "Filter.Tendsto": ("Mathlib.Order.Filter", 5000),
    }
    return nameindex.NameIndex.from_names(counts)


class TokenizationTest(unittest.TestCase):
    def test_camel_case_names_split_into_words(self):
        self.assertEqual(nameindex.index_tokens("InnerProductSpace"),
                         ("inner", "product", "space"))

    def test_namespace_prefixes_are_dropped(self):
        # "MeasureTheory" says where the constant lives, not what it means, so
        # keeping it would stop "uniformly integrable" from ever matching.
        tokens = nameindex.index_tokens("MeasureTheory.UniformIntegrable")
        self.assertIn("uniform", tokens)
        self.assertIn("integrable", tokens)
        self.assertNotIn("measure", tokens)

    def test_predicate_prefixes_are_kept(self):
        # `is`/`has` are the signal in IsBounded and HasSum, not stopwords.
        self.assertIn("is", nameindex.index_tokens("Bornology.IsBounded"))

    def test_english_inflection_is_normalized_towards_the_formal_side(self):
        self.assertEqual(nameindex.phrase_tokens("uniformly integrable"),
                         ("uniform", "integrable"))
        self.assertIn("space", nameindex.phrase_tokens("spaces"))


class LookupTest(unittest.TestCase):
    def setUp(self):
        self.index = small_index()

    def test_exact_phrase_resolves(self):
        candidates = self.index.lookup("uniformly integrable")
        self.assertEqual(candidates[0].name, "MeasureTheory.UniformIntegrable")
        self.assertEqual(candidates[0].score, 1.0)

    def test_multi_word_phrase_resolves(self):
        self.assertEqual(self.index.lookup("complete space")[0].name, "CompleteSpace")

    def test_partial_overlap_does_not_resolve(self):
        # "space" alone must not pick a namesake: a one-token accident is not a
        # resolution, and a false match is worse than an honest miss.
        self.assertEqual(self.index.lookup("space"), ())

    def test_unrelated_phrase_does_not_resolve(self):
        self.assertEqual(self.index.lookup("elliptic curve"), ())

    def test_frequency_breaks_ties(self):
        candidates = self.index.lookup("measurable")
        self.assertEqual(candidates[0].name, "Measurable")

    def test_synonyms_are_out_of_reach_by_construction(self):
        # The documented limitation, asserted so it cannot be forgotten: name
        # matching shares no token between "Hilbert space" and InnerProductSpace,
        # so bridging that gap needs a different backend behind the Grounder
        # protocol, not a threshold tweak.
        names = [c.name for c in self.index.lookup("hilbert space", limit=20)]
        self.assertNotIn("InnerProductSpace", names)


class GroundTreeTest(unittest.TestCase):
    def setUp(self):
        self.index = small_index()

    def test_grounding_annotates_without_rewriting(self):
        # The node must stay an Unknown so that "started unresolved" is still
        # countable and metrics can be computed with and without grounding.
        tree = N("TypeClass", "", (N("Unknown", "uniformly integrable"),))
        stats: dict[str, int] = {}
        grounded = nameindex.ground_tree(tree, self.index, stats=stats)
        term = grounded.children[0]
        self.assertEqual(term.kind, "Unknown")
        self.assertEqual(term.label, "uniformly integrable")
        self.assertEqual(term.attr("ground"), "MeasureTheory.UniformIntegrable")
        self.assertEqual(stats["grounded_terms"], 1)

    def test_unresolved_terms_are_counted_not_hidden(self):
        tree = N("Unknown", "elliptic curve")
        stats: dict[str, int] = {}
        nameindex.ground_tree(tree, self.index, stats=stats)
        self.assertEqual(stats["unresolved_terms"], 1)
        self.assertEqual(stats.get("grounded_terms", 0), 0)

    def test_opaque_notation_is_refused_rather_than_matched(self):
        # `\fT` is an unexpanded project macro; matching it to a short Lean name
        # would be coincidence presented as meaning.
        tree = N("Unknown", "fT", attrs=(("opaque", "user_macro"),))
        stats: dict[str, int] = {}
        grounded = nameindex.ground_tree(tree, self.index, stats=stats)
        self.assertIsNone(grounded.attr("ground"))
        self.assertEqual(stats["opaque_terms"], 1)
        self.assertEqual(stats.get("unknown_terms", 0), 0)

    def test_null_grounder_resolves_nothing(self):
        # Exists so grounding's contribution is a measured difference.
        tree = N("Unknown", "uniformly integrable")
        grounded = nameindex.ground_tree(tree, nameindex.NullGrounder())
        self.assertIsNone(grounded.attr("ground"))

    def test_grounded_constants_are_collectable_for_metrics(self):
        tree = N("And", "", (N("Unknown", "measurable"),
                             N("Unknown", "uniformly integrable")))
        grounded = nameindex.ground_tree(tree, self.index)
        names = set(nameindex.grounded_constants(grounded))
        self.assertEqual(names, {"Measurable", "MeasureTheory.UniformIntegrable"})

    def test_unresolved_terms_are_reportable(self):
        tree = N("And", "", (N("Unknown", "measurable"), N("Unknown", "widget")))
        grounded = nameindex.ground_tree(tree, self.index)
        self.assertEqual(list(nameindex.unresolved_terms(grounded)), ["widget"])

    def test_tree_shape_is_preserved(self):
        tree = N("Forall", "E", (N("Unknown", "measurable"), N("Var", "x")))
        grounded = nameindex.ground_tree(tree, self.index)
        self.assertEqual(grounded.size(), tree.size())
        self.assertEqual(ir.skeleton(grounded), ir.skeleton(tree))


class PersistenceTest(unittest.TestCase):
    def test_index_round_trips_through_disk(self):
        import tempfile
        from pathlib import Path

        original = small_index()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.json"
            original.save(path)
            restored = nameindex.NameIndex.load(path)
        self.assertEqual(len(restored), len(original))
        self.assertEqual(restored.lookup("complete space")[0].name, "CompleteSpace")


if __name__ == "__main__":
    unittest.main()
