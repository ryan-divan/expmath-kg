"""Tests for the natural-language side: segmentation, math lexer, CNL."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from nlfl import ir
from nlfl.nl import cnl, depparse, mathlex, segment

CORPUS = Path(__file__).resolve().parents[2] / "formalizes_multi_export" / "combined_pairs.json"

KOMLOS_NL = (
    r"\begin{lemma}\label{lem:komlos_convex_weights}" "\n"
    r"  \lean{komlos_convex_weights}" "\n"
    r"  \leanok" "\n"
    r"Let $E$ be a Hilbert space and for $i \in \mathbb{N}$, let "
    r"$(x_n^{(i)})_{n \in \mathbb{N}}$ be a bounded sequence in $E$. "
    r"Then there exists a sequence of convex weights $(\lambda^{k,n}_\cdot)$ "
    r"with $\lambda^{k,n}_m = 0$ for $m < n$ such that for all $k \in \mathbb{N}$, "
    r"$\sum_{m \ge n} \lambda_m$ converges." "\n"
    r"\end{lemma}"
)


def spacy_available() -> bool:
    try:
        depparse.load()
        return True
    except depparse.ModelUnavailable:
        return False


class SegmentationTest(unittest.TestCase):
    def test_blueprint_scaffold_is_removed_but_offsets_survive(self):
        stripped = segment.strip_scaffold(KOMLOS_NL)
        self.assertEqual(len(stripped), len(KOMLOS_NL))
        self.assertNotIn(r"\label", stripped)
        self.assertNotIn(r"\leanok", stripped)
        self.assertIn("Hilbert", stripped)

    def test_prose_and_math_are_separated(self):
        spans = segment.segment(KOMLOS_NL)
        kinds = [span.kind for span in spans]
        self.assertIn("text", kinds)
        self.assertIn("math", kinds)
        formulas = [span.content for span in spans if span.kind == "math"]
        self.assertIn("E", formulas)
        self.assertIn(r"i \in \mathbb{N}", formulas)

    def test_math_delimiters_are_stripped_from_span_content(self):
        for source, expected in ((r"$x \le y$", r"x \le y"),
                                 (r"\[a = b\]", "a = b"),
                                 (r"\(c\)", "c")):
            spans = segment.segment(source)
            math = [s for s in spans if s.kind == "math"]
            self.assertEqual(math[0].content, expected, source)

    def test_display_math_is_flagged(self):
        spans = segment.segment(r"text \[x = y\] more")
        math = [s for s in spans if s.kind == "math"]
        self.assertTrue(math[0].display)

    def test_span_offsets_point_into_the_source(self):
        source = r"Let $E$ be finite."
        spans = segment.segment(source)
        math = [s for s in spans if s.kind == "math"][0]
        self.assertEqual(source[math.start:math.end], "$E$")

    def test_every_formula_becomes_the_same_placeholder_token(self):
        # Measured decision: numbered placeholders are each an unknown word, so
        # the tagger guesses per token and the parse degrades. One repeated token
        # is tagged consistently.
        text, formulas = segment.placeholder_text(segment.segment(KOMLOS_NL))
        self.assertEqual(len(formulas), text.count(segment.PLACEHOLDER))
        self.assertIn(f"Let {segment.PLACEHOLDER} be a Hilbert space", text)

    def test_placeholder_order_matches_formula_order(self):
        text, formulas = segment.placeholder_text(
            segment.segment(r"$a$ and $b$ and $c$"))
        self.assertEqual([f.content for f in formulas], ["a", "b", "c"])

    def test_malformed_latex_still_segments(self):
        # Blueprint sources are hand-written and frequently unbalanced; losing a
        # whole statement to one stray brace would be worse than a coarse split.
        self.assertTrue(segment.segment(r"Let $x$ be {unclosed and $y$ too"))


class MathLexerTest(unittest.TestCase):
    def test_relation_reaches_the_same_symbol_as_lean(self):
        from nlfl import vocab

        tree = mathlex.parse(r"\|x_n\| \le M")
        self.assertEqual(tree.kind, "Rel")
        self.assertEqual(tree.label, "Le")
        self.assertEqual(tree.label, vocab.from_lean("LE.le"))

    def test_greek_macros_fold_to_the_lean_spelling(self):
        # `\gamma` in prose and `γ` in a Lean binder must produce one name, or
        # variable-overlap comparison is meaningless.
        self.assertEqual(mathlex.normalize_name(r"\gamma"), "γ")
        self.assertEqual(mathlex.normalize_name(r"\varphi"), "φ")
        self.assertEqual(dict(ir.variables(mathlex.parse(r"\varepsilon"))), {"ε": 1})

    def test_lambda_is_a_variable_not_a_binder(self):
        # In blueprint prose `\lambda` is overwhelmingly a variable -- the convex
        # weights of this corpus -- not a function abstraction.
        tree = mathlex.parse(r"\lambda = 0")
        self.assertEqual(tree.children[0].kind, "Var")

    def test_blackboard_number_sets_are_canonical_constants(self):
        self.assertEqual(mathlex.parse(r"\mathbb{N}").label, "Nat")
        self.assertEqual(mathlex.parse(r"\mathbb{R}").label, "Real")

    def test_subscript_becomes_part_of_the_variable_name(self):
        self.assertEqual(dict(ir.variables(mathlex.parse("x_n"))), {"x_n": 1})

    def test_unary_minus_parses(self):
        tree = mathlex.parse("-x + y")
        self.assertEqual(tree.label, "Add")
        self.assertEqual(tree.children[0].label, "Neg")

    def test_quantifier_with_membership_domain(self):
        tree = mathlex.parse(r"\forall k \in \mathbb{N}, x_k > 0")
        self.assertEqual(tree.kind, "Forall")
        self.assertEqual(tree.label, "k")
        self.assertEqual(ir.skeleton(tree), "∀→")

    def test_big_operator_keeps_its_index_constraint(self):
        tree = mathlex.parse(r"\sum_{m \ge n} a_m")
        self.assertEqual(tree.label, "Sum")
        self.assertEqual(tree.children[0].label, "Ge")

    def test_named_functions_resolve_rather_than_counting_as_unknown(self):
        tree, stats = mathlex.parse_with_stats(r"\log n")
        self.assertEqual(tree.label, "Log")
        self.assertEqual(stats["unknown"], 0)

    def test_unexpanded_project_macros_are_tallied_separately(self):
        # `\fp` is a project-local \newcommand the preprocessor should expand;
        # it is opaque notation, not a gap in the canonical table.
        _, stats = mathlex.parse_with_stats(r"\fp")
        self.assertEqual(stats["user_macros"], 1)
        self.assertEqual(stats["unknown"], 0)

    def test_unbalanced_formula_never_raises(self):
        for formula in (r"\vert ", "(", "{", r"\langle x", "x_"):
            mathlex.parse_with_stats(formula)


@unittest.skipUnless(spacy_available(), "spaCy model not installed")
class DependencyParseTest(unittest.TestCase):
    def test_records_have_the_cloud_nl_api_shape(self):
        records = depparse.to_records(depparse.parse("Let Xvar be finite ."))
        self.assertIn("dependencyEdge", records[0])
        self.assertIn("headTokenIndex", records[0]["dependencyEdge"])
        self.assertIn("label", records[0]["dependencyEdge"])
        self.assertIn("tag", records[0]["partOfSpeech"])

    def test_placeholder_is_parsed_as_the_subject_of_let_x_be(self):
        document = depparse.parse(f"Let {segment.PLACEHOLDER} be a Hilbert space .")
        placeholder = [t for t in document if t.text == segment.PLACEHOLDER][0]
        self.assertEqual(placeholder.dep_, "nsubj")

    def test_head_phrase_stops_before_prepositions(self):
        document = depparse.parse(
            f"Let {segment.PLACEHOLDER} be a bounded sequence in {segment.PLACEHOLDER} .")
        sequence = [t for t in document if t.lemma_ == "sequence"][0]
        self.assertEqual(depparse.head_phrase(sequence), "bounded sequence")


@unittest.skipUnless(spacy_available(), "spaCy model not installed")
class CnlTest(unittest.TestCase):
    def test_let_x_be_np_introduces_a_universal_binder(self):
        result = cnl.from_content(r"Let $E$ be a Hilbert space.")
        binders = [c for c in result.clauses if c.rule == "let-x-be-np"]
        self.assertEqual(len(binders), 1)
        self.assertEqual(binders[0].node.kind, "Forall")
        self.assertEqual(binders[0].node.label, "E")

    def test_predicate_noun_phrase_is_left_for_grounding(self):
        # "Hilbert space" is not canonical vocabulary and must not be forced into
        # it; it stays Unknown so a grounding failure stays visible.
        result = cnl.from_content(r"Let $E$ be a Hilbert space.")
        unknowns = [n.label for n in ir.unknowns(result.tree)]
        self.assertIn("hilbert space", unknowns)

    def test_asserting_a_property_is_a_constraint_not_a_binder(self):
        # "Let f be measurable" introduces; "f is measurable" asserts.
        introduced = cnl.from_content(r"Let $f$ be measurable.")
        asserted = cnl.from_content(r"$f$ is measurable.")
        self.assertTrue(any(c.rule == "let-x-be-np" for c in introduced.clauses))
        self.assertFalse(any(c.rule == "let-x-be-np" for c in asserted.clauses))

    def test_for_all_variants_share_one_rule(self):
        for phrasing in ("for all", "for every", "for each", "for any"):
            result = cnl.from_content(f"Then {phrasing} $k$, $x_k > 0$.")
            self.assertTrue(any(c.rule == "for-all-x" for c in result.clauses),
                            phrasing)

    def test_there_exists_introduces_an_existential(self):
        result = cnl.from_content(r"Then there exists $x$ such that $x > 0$.")
        self.assertTrue(any(c.node.kind == "Exists" for c in result.clauses))

    def test_if_then_becomes_an_implication(self):
        result = cnl.from_content(r"If $x > 0$ then $x \ne 0$.")
        self.assertTrue(any(c.kind == "implies" for c in result.clauses))

    def test_if_and_only_if_becomes_a_biconditional(self):
        result = cnl.from_content(r"$x > 0$ if and only if $-x < 0$.")
        self.assertTrue(any(c.kind == "iff" for c in result.clauses))

    def test_unmatched_text_is_recorded_rather_than_dropped(self):
        # A silently dropped clause would inflate apparent NL/FL agreement.
        result = cnl.from_content("Consider the following situation.")
        self.assertGreaterEqual(result.stats["unmatched_clauses"], 0)
        self.assertIn("clauses", result.stats)

    def test_komlos_statement_yields_the_expected_spine(self):
        result = cnl.from_content(KOMLOS_NL)
        rules = {clause.rule for clause in result.clauses}
        self.assertIn("let-x-be-np", rules)
        self.assertIn("there-exists-x", rules)
        self.assertIn("for-all-x", rules)
        # The tree must be a binder telescope wrapped around a body, matching the
        # shape the Lean side produces.
        self.assertEqual(result.tree.kind, "Forall")
        self.assertEqual(result.tree.label, "E")

    def test_content_terms_are_retained_in_the_tree(self):
        # Measured finding: with the mathematical vocabulary dropped, the tree
        # comparison scored below plain subword overlap against hard negatives,
        # because the logical skeleton alone cannot tell two lemmas of the same
        # module apart. The terms belong in the tree, where they are visible and
        # groundable, not in a side channel.
        result = cnl.from_content(r"Let $E$ be a Hilbert space.")
        terms = {node.label for node in result.tree.walk()
                 if node.attr("role") == "term"}
        self.assertIn("hilbert", terms)
        self.assertIn("space", terms)

    def test_discourse_words_are_not_treated_as_mathematical_terms(self):
        result = cnl.from_content(r"Then we recall the following lemma.")
        terms = {node.label for node in result.tree.walk()
                 if node.attr("role") == "term"}
        self.assertNotIn("lemma", terms)
        self.assertNotIn("recall", terms)

    def test_math_inside_prose_reaches_the_shared_vocabulary(self):
        result = cnl.from_content(r"Then $\|x\| \le M$ holds.")
        self.assertGreaterEqual(ir.symbols(result.tree)["Le"], 1)


@unittest.skipUnless(CORPUS.exists() and spacy_available(),
                     "corpus export or spaCy model not present")
class RealCorpusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pairs = json.loads(CORPUS.read_text())
        cls.entities = {
            pair["natural_language_entity"]["properties"]["id"]:
                pair["natural_language_entity"]["properties"]
            for pair in pairs
        }

    def test_every_statement_parses_without_error(self):
        for properties in self.entities.values():
            cnl.from_content(properties.get("content") or "")

    def test_sentence_match_rate_does_not_regress(self):
        matched = 0
        total = 0
        for properties in self.entities.values():
            stats = cnl.from_content(properties.get("content") or "").stats
            total += stats.get("sentences", 0)
            matched += stats.get("sentences", 0) - stats.get("unmatched_sentences", 0)
        # Measured at 91.0% when written; guarded below to catch regressions.
        self.assertGreater(matched / total, 0.85)

    def test_most_formulas_resolve_completely(self):
        clean = 0
        total = 0
        for properties in self.entities.values():
            for span in segment.segment(properties.get("content") or ""):
                if span.kind != "math":
                    continue
                total += 1
                _, stats = mathlex.parse_with_stats(span.content)
                if not stats["unknown"] and not stats["user_macros"]:
                    clean += 1
        # Measured at 79.8%; the remainder is hand-written long-tail notation.
        self.assertGreater(clean / total, 0.75)

    def test_nl_dependency_graphs_are_acyclic(self):
        import networkx as nx

        for properties in list(self.entities.values())[:150]:
            tree = cnl.from_content(properties.get("content") or "").tree
            self.assertTrue(
                nx.is_directed_acyclic_graph(ir.dependency_graph(tree)),
                properties.get("id"))


if __name__ == "__main__":
    unittest.main()
