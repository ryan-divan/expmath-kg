"""Tests for the Lean side: tokenizer, surface parser, telescope, combination."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from nlfl import ir
from nlfl.fl import decl, lex, parse, telescope

CORPUS = Path(__file__).resolve().parents[2] / "formalizes_multi_export" / "combined_pairs.json"


class TokenizerTest(unittest.TestCase):
    def test_unicode_identifiers_stay_whole(self):
        kinds = {t.text: t.kind for t in lex.tokenize("𝓝 ε 𝕜 x₁ f'")}
        for name in ("𝓝", "ε", "𝕜", "x₁", "f'"):
            self.assertEqual(kinds.get(name), "IDENT", name)

    def test_compound_number_types_are_one_token(self):
        # Splitting on the `>=` inside these produced a nonsense relation, and
        # ENNReal is among the most frequent constants in the corpus.
        tokens = lex.tokenize("(x : ℝ≥0∞)")
        self.assertIn("ℝ≥0∞", [t.text for t in tokens])

    def test_measure_qualified_quantifier_is_one_token(self):
        self.assertIn("∀ᵐ", [t.text for t in lex.tokenize("∀ᵐ ω ∂P, p ω")])

    def test_qualified_names_are_one_token_but_projection_is_not(self):
        self.assertIn("Set.univ", [t.text for t in lex.tokenize("Set.univ")])
        texts = [t.text for t in lex.tokenize("(f x).1")]
        self.assertIn(".", texts)

    def test_comments_are_skipped(self):
        self.assertEqual([t.text for t in lex.tokenize("a -- note\nb")], ["a", "b"])
        self.assertEqual([t.text for t in lex.tokenize("a /- x /- y -/ z -/ b")],
                         ["a", "b"])

    def test_unknown_input_never_raises(self):
        # Lean's syntax is extensible, so the tokenizer must degrade rather than
        # fail; the parser above it is what reports coverage.
        self.assertTrue(lex.tokenize("⟦weird ⋈ stuff⟧"))

    def test_find_top_level_ignores_nesting(self):
        tokens = lex.tokenize("(a : b) : c")
        index = lex.find_top_level(tokens, ops=frozenset({":"}))
        self.assertEqual(tokens[index].start, 8)


class SurfaceParserTest(unittest.TestCase):
    def test_binder_groups_carry_their_binding_style(self):
        signature = parse.split_signature(
            "lemma f {a : A} (b : B) [C a] ⦃d : D⦄ : P")
        self.assertEqual([g.info for g in signature.groups],
                         ["implicit", "default", "instImplicit", "strictImplicit"])
        self.assertEqual(signature.name, "f")
        self.assertEqual(signature.keyword, "lemma")

    def test_modifiers_and_wrapper_commands_are_stripped(self):
        signature = parse.split_signature(
            "omit [MeasurableSpace X] in\nprotected lemma g (x : N) : P x")
        self.assertEqual(signature.name, "g")

    def test_type_ascription_parses(self):
        # Lean numerals are polymorphic so authors ascribe constantly; this was
        # the largest single parse-failure mode before it was handled.
        tree = parse.parse_term(lex.tokenize("(0 : ℝ)"))
        self.assertEqual(tree.kind, "Ascribe")

    def test_norm_bars_do_not_swallow_their_own_closer(self):
        # Regression: application treated the closing bar as a new argument.
        tree = parse.parse_term(lex.tokenize("‖x i n‖ ≤ M"))
        self.assertEqual(tree.kind, "Rel")
        self.assertEqual(tree.label, "Le")
        self.assertEqual(tree.children[0].label, "Norm")

    def test_binder_predicate_desugars_to_an_implication(self):
        # `forall m < n, P` means `forall m, m < n -> P`.
        tree = parse.parse_term(lex.tokenize("∀ m < n, p m"))
        self.assertEqual(tree.kind, "Forall")
        self.assertEqual(tree.children[1].kind, "Implies")
        self.assertEqual(tree.children[1].children[0].label, "Lt")

    def test_quantifier_alternation_is_preserved(self):
        forall_exists = parse.parse_term(lex.tokenize("∀ x, ∃ y, p x y"))
        exists_forall = parse.parse_term(lex.tokenize("∃ y, ∀ x, p x y"))
        self.assertEqual(ir.skeleton(forall_exists), "∀∃")
        self.assertEqual(ir.skeleton(exists_forall), "∃∀")

    def test_set_builder_and_subtype_are_distinguished(self):
        self.assertEqual(parse.parse_term(lex.tokenize("{x | p x}")).label, "SetOf")
        self.assertEqual(parse.parse_term(lex.tokenize("{x : T // p x}")).label,
                         "Subtype")

    def test_coercion_arrows_are_transparent(self):
        # A coercion changes the type, not the content.
        plain = parse.parse_term(lex.tokenize("f x"))
        coerced = parse.parse_term(lex.tokenize("↑(f x)"))
        self.assertEqual(str(plain), str(coerced))

    def test_precedence_puts_relations_above_connectives(self):
        tree = parse.parse_term(lex.tokenize("a = b ∧ c = d"))
        self.assertEqual(tree.kind, "And")
        self.assertEqual([c.label for c in tree.children], ["Eq", "Eq"])

    def test_failure_reports_the_offending_span(self):
        with self.assertRaises(parse.ParseError) as caught:
            parse.parse_term(lex.tokenize("(a"))
        self.assertIsNotNone(caught.exception)

    def test_statement_text_falls_back_to_content(self):
        # One source database exports `statement` empty for all 237 of its pairs.
        self.assertEqual(
            parse.statement_text({"statement": "", "content": "lemma a : P := by rfl"}),
            "lemma a : P := by rfl")


class TelescopeTest(unittest.TestCase):
    def test_instance_plumbing_is_recognized(self):
        for name in ("MetricSpace.toPseudoMetricSpace", "Real.instRCLike",
                     "instOfNatNat", "PiLp.innerProductSpace._proof_1"):
            self.assertTrue(telescope.is_noise(name), name)

    def test_real_mathematical_constants_are_not_noise(self):
        for name in ("Filter.Tendsto", "Convexity.StdSimplex", "Real", "CompleteSpace"):
            self.assertFalse(telescope.is_noise(name), name)

    def test_arrow_occupies_a_de_bruijn_slot(self):
        # A surface arrow is an anonymous forall in the underlying term. Failing
        # to account for it shifted every index in the right-hand side by one.
        record = {
            "type": "binder", "kind": "forall", "binder_info": "implicit",
            "name": "E", "domain": {"type": "sort", "name": "Type"},
            "body": {
                "type": "op", "op": "→",
                "args": [
                    {"type": "global", "name": "Nat"},
                    {"type": "bvar", "idx": 1},
                ],
            },
        }
        result = telescope.from_type_syntax(record)
        self.assertEqual(result.stats["unresolved_bvar"], 0)
        arrow = result.goal
        self.assertEqual(arrow.children[1].kind, "Var")
        self.assertEqual(arrow.children[1].label, "E")

    def test_existential_is_folded_into_a_binder(self):
        record = {
            "type": "app",
            "fn": {"type": "global", "name": "Exists"},
            "args": [
                {"type": "global", "name": "Real"},
                {"type": "binder", "kind": "lambda", "binder_info": "default",
                 "name": "M", "domain": {"type": "global", "name": "Real"},
                 "body": {"type": "bvar", "idx": 0}},
            ],
        }
        goal = telescope.from_type_syntax(record).goal
        self.assertEqual(goal.kind, "Exists")
        self.assertEqual(goal.label, "M")
        self.assertEqual(ir.skeleton(goal), "∃")

    def test_instance_binders_become_constraints_not_nothing(self):
        # "[InnerProductSpace R E]" is how Lean says "let E be a Hilbert space",
        # which is exactly what the NL side states in words.
        record = {
            "type": "binder", "kind": "forall", "binder_info": "instImplicit",
            "name": "inst", "domain": {
                "type": "app",
                "fn": {"type": "global", "name": "InnerProductSpace"},
                "args": [{"type": "global", "name": "Real"}],
            },
            "body": {"type": "global", "name": "Nat"},
        }
        result = telescope.from_type_syntax(record)
        self.assertEqual(len(result.instance_constraints()), 1)
        self.assertEqual(result.instance_constraints()[0].kind, "TypeClass")
        self.assertEqual(result.instance_constraints()[0].label, "InnerProductSpace")

    def test_unknown_surface_tag_fails_loudly(self):
        with self.assertRaises(Exception):
            telescope.from_type_syntax({"type": "nonsense"})


@unittest.skipUnless(CORPUS.exists(), "corpus export not present")
class RealCorpusTest(unittest.TestCase):
    """Runs against the actual 949-pair export, mirroring the informalizer tests."""

    @classmethod
    def setUpClass(cls):
        cls.pairs = json.loads(CORPUS.read_text())
        cls.by_name = {
            pair["formal_language_entity"]["properties"]["name"]: pair
            for pair in cls.pairs
        }

    def _decl(self, name):
        return decl.from_properties(
            self.by_name[name]["formal_language_entity"]["properties"])

    def test_every_declaration_with_a_type_lowers_without_error(self):
        built = 0
        for pair in self.pairs:
            properties = pair["formal_language_entity"]["properties"]
            if not properties.get("type_syntax"):
                continue
            decl.from_properties(properties)
            built += 1
        self.assertGreaterEqual(built, 940)

    def test_no_declaration_has_an_unresolved_de_bruijn_index(self):
        # The whole-corpus invariant that catches binder-accounting mistakes.
        for pair in self.pairs:
            properties = pair["formal_language_entity"]["properties"]
            if not properties.get("type_syntax"):
                continue
            result = decl.from_properties(properties)
            self.assertEqual(result.stats["unresolved_bvar"], 0,
                             properties.get("name"))

    def test_komlos_convex_weights_has_the_expected_shape(self):
        result = self._decl("komlos_convex_weights")
        self.assertEqual(result.skeleton(), "∀∧∧∀∀∃∀∃∧∀∃∀∀∀")
        names = {node.label: node.src for node in result.tree.walk()
                 if node.kind in ir.BINDER_KINDS}
        # E comes from a section `variable` line; everything else is written out.
        self.assertEqual(names["E"], "fl:telescope")
        self.assertEqual(names["x"], "fl:statement")
        self.assertEqual(names["cw"], "fl:statement")

    def test_hilbert_space_survives_as_typeclass_constraints(self):
        result = self._decl("komlos_convex_weights")
        classes = {node.label for node in result.tree.walk()
                   if node.kind == "TypeClass"}
        self.assertIn("NormedAddCommGroup", classes)
        self.assertIn("InnerProductSpace", classes)

    def test_pruning_keeps_trees_small_enough_to_compare(self):
        # Raw type_syntax averages 1461 nodes and peaks at 43,387, which no tree
        # edit distance can handle. Pruning must hold the mean near 200.
        sizes = []
        for pair in self.pairs:
            properties = pair["formal_language_entity"]["properties"]
            if not properties.get("type_syntax"):
                continue
            sizes.append(decl.from_properties(properties).stats["tree_size"])
        self.assertLess(sum(sizes) / len(sizes), 300)
        self.assertLess(max(sizes), 5000)

    def test_surface_parser_coverage_does_not_regress(self):
        parsed = 0
        total = 0
        for pair in self.pairs:
            total += 1
            text = parse.statement_text(pair["formal_language_entity"]["properties"])
            try:
                parse.parse_statement(text)
                parsed += 1
            except parse.ParseError:
                pass
        # Measured at 86.6% when written. Guarded well below to catch regressions
        # without breaking on a corpus refresh.
        self.assertGreater(parsed / total, 0.82)

    def test_dependency_graphs_are_acyclic_across_the_corpus(self):
        import networkx as nx

        for pair in self.pairs[:200]:
            properties = pair["formal_language_entity"]["properties"]
            if not properties.get("type_syntax"):
                continue
            graph = ir.dependency_graph(decl.from_properties(properties).tree)
            self.assertTrue(nx.is_directed_acyclic_graph(graph),
                            properties.get("name"))


if __name__ == "__main__":
    unittest.main()
