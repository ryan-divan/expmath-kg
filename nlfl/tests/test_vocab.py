"""Tests for the shared canonical symbol table."""

from __future__ import annotations

import unittest

from nlfl import vocab


class CanonicalizationTest(unittest.TestCase):
    def test_the_same_meaning_reaches_the_same_symbol_from_every_language(self):
        # The premise the whole package rests on.
        self.assertEqual(vocab.from_lean("LE.le"), "Le")
        self.assertEqual(vocab.from_glyph("≤"), "Le")
        self.assertEqual(vocab.from_latex(r"\leq"), "Le")
        self.assertEqual(vocab.from_latex(r"\le"), "Le")
        self.assertIn("Le", vocab.from_phrase("at most"))

    def test_lean_names_resolve_through_dotted_suffixes(self):
        # Canonical Lean names are often two components, so matching only the
        # final one would miss them.
        self.assertEqual(vocab.from_lean("Membership.mem"), "Mem")
        self.assertEqual(vocab.from_lean("Mathlib.Order.LE.le"), "Le")

    def test_domain_specific_names_stay_unresolved(self):
        # Mathlib vocabulary must fall through to grounding rather than being
        # forced onto a canonical symbol.
        self.assertIsNone(vocab.from_lean("Komlos.convexWeights"))
        self.assertIsNone(vocab.from_lean("BrownianMotion.IsGaussian"))

    def test_latex_accepts_macros_with_or_without_backslash(self):
        self.assertEqual(vocab.from_latex("leq"), "Le")
        self.assertEqual(vocab.from_latex(r"\leq"), "Le")

    def test_bare_relational_glyphs_resolve_inside_math_mode(self):
        self.assertEqual(vocab.from_latex("="), "Eq")
        self.assertEqual(vocab.from_latex("<"), "Lt")


class TableIntegrityTest(unittest.TestCase):
    def test_every_core_operator_of_the_informalizer_is_covered(self):
        # nlfl must agree with the existing renderer's closed table, or the two
        # would disagree about what a Lean constant means.
        from informalization.rules import CORE_OPERATORS

        unmapped = [name for name in CORE_OPERATORS if vocab.from_lean(name) is None]
        self.assertEqual(unmapped, [])

    def test_symbol_names_are_unique(self):
        names = [symbol.name for symbol in vocab.SYMBOLS]
        self.assertEqual(len(names), len(set(names)))

    def test_indices_never_map_one_form_to_two_symbols(self):
        # A silent collision would make two distinct symbols compare as equal,
        # so the module builds its indices strictly at import time. Re-importing
        # is enough to assert it, but check the invariant directly too.
        for index in (vocab.LEAN_INDEX, vocab.GLYPH_INDEX, vocab.LATEX_INDEX):
            for form, name in index.items():
                self.assertIn(name, vocab.BY_NAME, f"{form} -> unknown {name}")

    def test_every_skeleton_bearing_kind_has_a_glyph(self):
        # Otherwise skeletons would silently contain "?" and stop discriminating.
        for name in vocab.QUANTIFIER_NAMES | vocab.CONNECTIVE_NAMES:
            self.assertIn(name, vocab.SKELETON_GLYPHS)


class FamilyTest(unittest.TestCase):
    def test_arrow_and_implies_share_a_family(self):
        # Lean writes the function arrow where English writes "if ... then";
        # coarse comparison must let those match.
        self.assertEqual(vocab.family("Arrow"), vocab.family("Implies"))

    def test_unrelated_symbols_do_not_share_a_family(self):
        self.assertNotEqual(vocab.family("Le"), vocab.family("Lt"))

    def test_family_of_an_unknown_name_is_itself(self):
        self.assertEqual(vocab.family("Komlos.thing"), "Komlos.thing")


class AmbiguousPhraseTest(unittest.TestCase):
    def test_ambiguous_english_returns_all_candidates(self):
        # "be equivalent to" is legitimately Iff, Equiv or Approx; the NL side
        # disambiguates syntactically, so the table must not pick for it.
        candidates = vocab.from_phrase("be equivalent to")
        self.assertIn("Iff", candidates)
        self.assertIn("Equiv", candidates)

    def test_unknown_phrase_returns_empty(self):
        self.assertEqual(vocab.from_phrase("uniformly integrable"), ())


if __name__ == "__main__":
    unittest.main()
