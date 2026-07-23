from __future__ import annotations

import json
from pathlib import Path
import unittest

from informalization import SchemaError, parse_expr, render_expr, render_syntax


def const(name: str) -> dict:
    return {"type": "const", "name": name, "levels": []}


def app(fn: dict, *args: dict) -> dict:
    for arg in args:
        fn = {"type": "app", "fn": fn, "arg": arg}
    return fn


class RendererTests(unittest.TestCase):
    def test_sample_shape_resolves_bvars_and_hides_instance(self):
        gamma = {"type": "sort", "level": {"type": "succ", "level": {"type": "param", "name": "w"}}}
        zero = app(const("OfNat.ofNat"), const("ENNReal"), {"type": "lit_nat", "value": 0}, const("ENNReal.instZero"))
        edist = app(const("EDist.edist"), {"type": "bvar", "idx": 3}, {"type": "bvar", "idx": 2}, {"type": "bvar", "idx": 1}, {"type": "bvar", "idx": 0})
        statement = app(const("Iff"), app(const("Eq"), const("ENNReal"), edist, zero), app(const("Eq"), {"type": "bvar", "idx": 3}, {"type": "bvar", "idx": 1}, {"type": "bvar", "idx": 0}))
        for name, info, domain in reversed([
            ("γ", "implicit", gamma), ("inst._@.hyg", "instImplicit", app(const("EMetricSpace"), {"type": "bvar", "idx": 0})),
            ("x", "implicit", {"type": "bvar", "idx": 1}), ("y", "implicit", {"type": "bvar", "idx": 2}),
        ]):
            statement = {"type": "forall", "binder_name": name, "binder_info": info, "domain": domain, "body": statement}
        result = render_expr(statement, declaration_kind="theorem")
        self.assertIn(r"for every type \gamma with EMetricSpace(\gamma)", result.text)
        self.assertNotIn("inst._@", result.text)
        self.assertIn(r"for every x and y: \gamma", result.text)
        self.assertIn(r"edist(\gamma, x, y) = 0 if and only if x = y", result.text)
        self.assertTrue(all(token.anchor.startswith("$") for token in result.tokens))

    def test_generic_identifier_is_preserved_and_normalized(self):
        result = render_expr(app(const("Mathlib.Topology.EMetricSpace.toPseudoEMetricSpace"), const("X")))
        token = next(t for t in result.tokens if t.text == "toPseudoEMetricSpace")
        self.assertEqual(token.source, "Mathlib.Topology.EMetricSpace.toPseudoEMetricSpace")
        self.assertEqual(token.normalized, "mathlib topology e metric space to pseudo e metric space")

    def test_all_defensive_node_paths(self):
        lam = {"type": "lam", "binder_name": "s", "binder_info": "strictImplicit", "domain": const("String"), "body": {"type": "bvar", "idx": 0}}
        let = {"type": "let", "name": "f", "decl_type": const("Fn"), "value": lam, "body": {"type": "proj", "type_name": "Pair", "idx": 1, "expr": {"type": "mdata", "key": "x", "expr": {"type": "bvar", "idx": 0}}}}
        result = render_expr(let)
        self.assertIn(r"let f: Fn := \lambda s: String, s in f.1", result.text)
        for fixture in [
            {"type": "fvar", "id": "free.1"}, {"type": "mvar", "id": "goal.2"},
            {"type": "lit_str", "value": "hello"}, {"type": "truncated", "reason": "max_expr_depth", "depth": 100},
        ]:
            self.assertTrue(render_expr(fixture).tokens)

    def test_non_dependent_forall_is_implication_in_theorem(self):
        expr = {"type": "forall", "binder_name": "h", "binder_info": "default", "domain": app(const("P"), const("x")), "body": app(const("Eq"), const("Nat"), const("x"), const("x"))}
        self.assertEqual(render_expr(expr, declaration_kind="theorem").text, "if P(x), then x = x")

    def test_membership_order_precedence_and_instance_plumbing(self):
        member = app(const("Membership.mem"), const("T"), const("SetT"), const("instMembership"), const("s"), const("x"))
        equality = app(const("Eq"), const("Prop"), member, app(const("Eq"), const("Nat"), const("x"), const("x")))
        self.assertEqual(render_expr(equality).text, r"(x \in s) = (x = x)")

    def test_all_universe_level_forms_parse_and_are_elided(self):
        level = {
            "type": "imax",
            "left": {"type": "max", "left": {"type": "param", "name": "u"}, "right": {"type": "mvar", "name": "v"}},
            "right": {"type": "truncated", "reason": "max_level_depth", "depth": 100},
        }
        self.assertEqual(render_expr({"type": "sort", "level": {"type": "succ", "level": level}}).text, r"\mathsf{Type}")

    def test_general_sort_is_not_mislabeled_as_type(self):
        expr = {"type": "forall", "binder_name": "ι", "binder_info": "implicit", "domain": {"type": "sort", "level": {"type": "param", "name": "u"}}, "body": app(const("Eq"), const("Sort"), {"type": "bvar", "idx": 0}, {"type": "bvar", "idx": 0})}
        self.assertIn(r"for every sort \iota", render_expr(expr).text)

    def test_unicode_math_alphabets_greek_and_scripts_become_tex(self):
        expr = {"type": "forall", "binder_name": "γ₁'", "binder_info": "implicit", "domain": {"type": "sort", "level": {"type": "succ", "level": {"type": "zero"}}}, "body": app(const("Eq"), const("Type"), const("𝕜"), {"type": "bvar", "idx": 0})}
        result = render_expr(expr)
        self.assertIn(r"\gamma_{1}^{\prime}", result.text)
        self.assertIn(r"\mathbb{k}", result.text)
        gamma = next(token for token in result.tokens if token.source == "γ₁'")
        self.assertEqual(gamma.normalized, "gamma 1 prime")

    def test_foundational_unary_and_set_operators(self):
        inverse = app(const("Inv.inv"), const("Real"), const("instInv"), const("x"))
        union = app(const("Union.union"), const("Set"), const("instUnion"), const("A"), const("B"))
        statement = app(const("Membership.mem"), const("X"), const("SetX"), const("instMembership"), union, inverse)
        self.assertEqual(render_expr(statement).text, r"x^{-1} \in A \cup B")

    def test_bad_schema_fails_loudly(self):
        with self.assertRaises(SchemaError):
            parse_expr({"type": {"type": "const", "name": "Nat"}, "name": "x"})
        with self.assertRaises(SchemaError):
            parse_expr({"type": "mystery"})

    def test_real_tester_corpus(self):
        path = Path(__file__).parents[2] / "math-kg-tools/lean-kg/v4.29.0-rc6/tester.json"
        if not path.exists():
            self.skipTest("real lean-kg fixture is not checked out")
        data = json.loads(path.read_text())
        declarations = [d for c in data["commands"] for d in c.get("declarations", []) if "type_expr" in d]
        self.assertEqual(len(declarations), 16)
        for declaration in declarations:
            result = render_syntax(declaration["type_syntax"], declaration_kind=declaration.get("kind"))
            self.assertTrue(result.text, declaration["name"])
            self.assertTrue(result.tokens, declaration["name"])

    def test_surface_tree_is_primary_and_preserves_anchors(self):
        syntax = {
            "type": "binder", "kind": "forall", "name": "γ", "binder_info": "implicit",
            "domain": {"type": "sort", "name": "Sort u+1"},
            "body": {"type": "op", "op": "=", "args": [
                {"type": "bvar", "idx": 0}, {"type": "global", "name": "Real", "module": "Mathlib.Data.Real.Basic"},
            ]},
        }
        result = render_syntax(syntax, declaration_kind="theorem")
        self.assertEqual(result.text, r"for every type \gamma, \gamma = \mathbb{R}")
        self.assertTrue(all(token.anchor.startswith("$") for token in result.tokens))

    def test_surface_defensive_nodes(self):
        syntax = {
            "type": "let", "name": "f", "decl_type": {"type": "global", "name": "Fn"},
            "value": {"type": "binder", "kind": "lambda", "name": "s", "binder_info": "strictImplicit", "domain": {"type": "global", "name": "String"}, "body": {"type": "bvar", "idx": 0}},
            "body": {"type": "proj", "type_name": "Pair", "idx": 1, "expr": {"type": "bvar", "idx": 0}},
        }
        self.assertIn(r"let f: Fn := \lambda s: String, s in f.1", render_syntax(syntax).text)
        for fixture in [
            {"type": "ident", "name": "x"}, {"type": "mvar", "name": "goal"},
            {"type": "lit_str", "value": "hello"}, {"type": "truncated", "reason": "max_surface_expr_depth", "depth": 40},
        ]:
            self.assertTrue(render_syntax(fixture).tokens)


if __name__ == "__main__":
    unittest.main()
