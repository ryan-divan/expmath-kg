"""Deterministic structural token renderer for kernel ``ExprRecord`` trees."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .latex import tex_constant, tex_identifier, tex_string
from .model import RenderResult, Token
from .rules import CORE_OPERATORS, display_binder_name, normalize_identifier, short_identifier
from .schema import Expr, Level, parse_expr


@dataclass(frozen=True)
class _Binder:
    name: str
    info: str
    path: str


def _token(kind: str, text: str, node: Expr, *, normalized: str | None = None, source: str | None = None) -> Token:
    return Token(kind, text, node.path, normalized, source)  # type: ignore[arg-type]


def _word(text: str, node: Expr) -> Token:
    return _token("word", text, node, normalized=text.casefold())


def _punct(text: str, node: Expr) -> Token:
    return _token("punctuation", text, node)


def _join(tokens: Iterable[Token]) -> str:
    tokens = list(tokens)
    result = ""
    no_space_before = {",", ".", ";", ":", ")", "]", "}"}
    no_space_after = {"(", "[", "{", "."}
    previous: Token | None = None
    for token in tokens:
        application_open = token.text == "(" and previous is not None and (
            previous.kind in {"identifier", "number"} or previous.text == ")"
        )
        tex_attachment = token.text.startswith(("^", "_"))
        if result and token.text not in no_space_before and result[-1] not in no_space_after and not application_open and not tex_attachment:
            result += " "
        result += token.text
        previous = token
    return result


def _sort_label(level: Any) -> str:
    if not isinstance(level, Level):
        return "sort"
    if level.tag == "zero":
        return "proposition"
    if level.tag == "succ":
        return "type"
    return "sort"


def _head_and_args(expr: Expr) -> tuple[Expr, list[Expr]]:
    args: list[Expr] = []
    node = expr
    while node.tag == "app":
        args.append(node.child("arg"))
        node = node.child("fn")
    args.reverse()
    return node, args


def _occurs(expr: Expr, target: int = 0, depth: int = 0) -> bool:
    if expr.tag == "bvar":
        return expr.data.get("idx") == target + depth
    if expr.tag in {"forall", "lam"}:
        return _occurs(expr.child("domain"), target, depth) or _occurs(expr.child("body"), target, depth + 1)
    if expr.tag == "let":
        return (
            _occurs(expr.child("decl_type"), target, depth)
            or _occurs(expr.child("value"), target, depth)
            or _occurs(expr.child("body"), target, depth + 1)
        )
    for value in expr.data.values():
        if isinstance(value, Expr) and _occurs(value, target, depth):
            return True
    return False


def _is_prop_shape(expr: Expr) -> bool:
    if expr.tag == "sort":
        return _sort_label(expr.data.get("level")) == "proposition"
    if expr.tag == "forall":
        return _is_prop_shape(expr.child("body"))
    head, _ = _head_and_args(expr)
    return head.tag == "const" and str(head.data.get("name")) in {
        "Eq", "HEq", "Iff", "And", "Or", "Not", "LT.lt", "LE.le",
        "GT.gt", "GE.ge", "Membership.mem", "Ne", "HasSubset.Subset", "Set.Subset",
        "True", "False",
    }


class Renderer:
    def __init__(self, declaration_kind: str | None = None):
        self.declaration_kind = declaration_kind

    def render(self, expr: Expr) -> RenderResult:
        proposition = self.declaration_kind in {"theorem", "lemma", "axiom"} or _is_prop_shape(expr)
        tokens = self._render(expr, [], proposition)
        return RenderResult(_join(tokens), tuple(tokens))

    def _render(self, expr: Expr, stack: list[_Binder], proposition: bool = False) -> list[Token]:
        tag = expr.tag
        if tag == "mdata":
            return self._render(expr.child("expr"), stack, proposition)
        if tag == "sort":
            label = _sort_label(expr.data.get("level"))
            text = {"proposition": r"\mathsf{Prop}", "type": r"\mathsf{Type}", "sort": r"\mathsf{Sort}"}[label]
            return [_token("identifier", text, expr, normalized=label, source=label)]
        if tag == "const":
            name = str(expr.data["name"])
            return [_token("identifier", tex_constant(name), expr, normalized=normalize_identifier(name), source=name)]
        if tag == "bvar":
            idx = int(expr.data["idx"])
            if idx >= len(stack):
                return [_token("placeholder", f"[unbound #{idx}]", expr, source=str(idx))]
            binder = stack[-1 - idx]
            return [_token("identifier", tex_identifier(binder.name), expr, normalized=normalize_identifier(binder.name), source=binder.path)]
        if tag == "fvar":
            ident = str(expr.data["id"])
            return [_token("identifier", tex_identifier(ident), expr, normalized=normalize_identifier(ident), source=ident)]
        if tag == "mvar":
            ident = str(expr.data["id"])
            return [_token("placeholder", f"?{ident}", expr, normalized=normalize_identifier(ident), source=ident)]
        if tag == "lit_nat":
            return [_token("number", str(expr.data["value"]), expr, source=str(expr.data["value"]))]
        if tag == "lit_str":
            value = str(expr.data["value"])
            return [_token("string", tex_string(value), expr, source=value)]
        if tag == "truncated":
            return [_token("placeholder", "[expression too deep to display]", expr, source=str(expr.data.get("reason", "truncated")))]
        if tag == "app":
            return self._application(expr, stack)
        if tag in {"forall", "lam"}:
            return self._binder(expr, stack, proposition)
        if tag == "let":
            name = display_binder_name(str(expr.data.get("name", "_")), len(stack))
            binder = _Binder(name, "default", expr.path)
            return [
                _word("let", expr), _token("identifier", tex_identifier(name), expr, normalized=normalize_identifier(name), source=str(expr.data.get("name", name))),
                _punct(":", expr), *self._render(expr.child("decl_type"), stack), _token("symbol", ":=", expr),
                *self._render(expr.child("value"), stack), _word("in", expr), *self._render(expr.child("body"), stack + [binder], proposition),
            ]
        if tag == "proj":
            return [
                *self._render(expr.child("expr"), stack), _punct(".", expr),
                _token("number", str(expr.data.get("idx", 0)), expr, source=str(expr.data.get("type_name", ""))),
            ]
        raise AssertionError(f"parser admitted unsupported tag {tag}")

    def _application(self, expr: Expr, stack: list[_Binder]) -> list[Token]:
        head, args = _head_and_args(expr)
        name = str(head.data.get("name")) if head.tag == "const" else None

        # Numerals elaborate to OfNat.ofNat type n instance. The middle item
        # is the literal; this is syntax plumbing rather than a domain rule.
        if name == "OfNat.ofNat" and len(args) >= 2:
            return self._render(args[-2], stack)

        if name in {"Exists", "ExistsUnique"} and args and args[-1].tag == "lam":
            lam = args[-1]
            binder_name = display_binder_name(str(lam.data.get("binder_name", "_")), len(stack))
            binder = _Binder(binder_name, str(lam.data.get("binder_info", "default")), lam.path)
            phrase = "there exists a unique" if name == "ExistsUnique" else "there exists"
            return [
                _word(phrase, expr),
                _token("identifier", tex_identifier(binder_name), lam, normalized=normalize_identifier(binder_name), source=str(lam.data.get("binder_name", binder_name))),
                _punct(":", lam), *self._render(lam.child("domain"), stack), _word("such that", expr),
                *self._render(lam.child("body"), stack + [binder], True),
            ]

        rule = CORE_OPERATORS.get(name or "")
        if rule and len(args) >= rule.arity:
            operands = args[-rule.arity:]
            if rule.reverse_operands:
                operands = list(reversed(operands))
            if rule.kind == "prefix":
                return [_word(rule.text, expr), *self._operator_operand(operands[0], stack, rule.precedence)]
            if rule.kind == "postfix":
                return [*self._operator_operand(operands[0], stack, rule.precedence), _token("symbol", rule.text, expr, normalized=rule.text)]
            left = self._operator_operand(operands[0], stack, rule.precedence)
            right = self._operator_operand(operands[1], stack, rule.precedence)
            op_kind = "word" if rule.kind == "phrase" else "symbol"
            return [*left, _token(op_kind, rule.text, expr, normalized=rule.text.casefold()), *right]

        visible_args = [arg for arg in args if not self._is_plumbing_argument(arg, stack)]
        if name is not None:
            tokens = [_token("identifier", tex_constant(name, applied=True), head, normalized=normalize_identifier(name), source=name)]
        else:
            tokens = self._render(head, stack)
        if visible_args:
            tokens.append(_punct("(", expr))
            for index, arg in enumerate(visible_args):
                if index:
                    tokens.append(_punct(",", expr))
                tokens.extend(self._render(arg, stack))
            tokens.append(_punct(")", expr))
        return tokens

    def _parenthesized(self, expr: Expr, stack: list[_Binder]) -> list[Token]:
        tokens = self._render(expr, stack, _is_prop_shape(expr))
        if expr.tag in {"forall", "lam", "let"}:
            return [_punct("(", expr), *tokens, _punct(")", expr)]
        return tokens

    def _operator_operand(self, expr: Expr, stack: list[_Binder], parent_precedence: int) -> list[Token]:
        tokens = self._render(expr, stack, _is_prop_shape(expr))
        head, args = _head_and_args(expr)
        child = CORE_OPERATORS.get(str(head.data.get("name"))) if head.tag == "const" and args else None
        if expr.tag in {"forall", "lam", "let"} or (
            child is not None and child.precedence <= parent_precedence
        ):
            return [_punct("(", expr), *tokens, _punct(")", expr)]
        return tokens

    @staticmethod
    def _is_instance_reference(expr: Expr, stack: list[_Binder]) -> bool:
        return expr.tag == "bvar" and int(expr.data["idx"]) < len(stack) and stack[-1 - int(expr.data["idx"])].info == "instImplicit"

    def _is_plumbing_argument(self, expr: Expr, stack: list[_Binder]) -> bool:
        if self._is_instance_reference(expr, stack):
            return True
        head, args = _head_and_args(expr)
        if head.tag != "const":
            return False
        short = short_identifier(str(head.data.get("name", "")))
        # Structure inheritance and synthesized instances use these stable
        # morphological prefixes throughout Lean. This rule is independent of
        # the particular class name following the prefix.
        return short.startswith("inst") or (bool(args) and short.startswith("to"))

    def _binder(self, expr: Expr, stack: list[_Binder], proposition: bool) -> list[Token]:
        name = display_binder_name(str(expr.data.get("binder_name", "_")), len(stack))
        info = str(expr.data.get("binder_info", "default"))
        binder = _Binder(name, info, expr.path)
        domain = expr.child("domain")
        body = expr.child("body")

        if expr.tag == "lam":
            return [
                _token("symbol", r"\lambda", expr, normalized="lambda"),
                _token("identifier", tex_identifier(name), expr, normalized=normalize_identifier(name), source=str(expr.data.get("binder_name", name))),
                _punct(":", expr), *self._render(domain, stack), _punct(",", expr),
                *self._render(body, stack + [binder], proposition),
            ]

        dependent = _occurs(body)
        if info == "instImplicit":
            constraints: list[tuple[Expr, list[_Binder]]] = []
            extended_stack = list(stack)
            tail = expr
            while tail.tag == "forall" and str(tail.data.get("binder_info")) == "instImplicit":
                constraints.append((tail.child("domain"), list(extended_stack)))
                instance_name = display_binder_name(str(tail.data.get("binder_name", "_")), len(extended_stack))
                extended_stack.append(_Binder(instance_name, "instImplicit", tail.path))
                tail = tail.child("body")
            tokens = [_word("assuming", expr)]
            for index, (constraint, constraint_stack) in enumerate(constraints):
                if index:
                    tokens.append(_word("and", constraint))
                tokens.extend(self._render(constraint, constraint_stack))
            tokens.append(_punct(",", expr))
            tokens.extend(self._render(tail, extended_stack, proposition))
            return tokens
        if not dependent:
            if proposition or _is_prop_shape(body):
                return [_word("if", expr), *self._render(domain, stack, True), _punct(",", expr), _word("then", expr), *self._render(body, stack + [binder], True)]
            return [*self._operator_operand(domain, stack, 5), _token("symbol", r"\to", expr, normalized="to"), *self._render(body, stack + [binder])]

        if domain.tag == "sort":
            return self._sort_telescope(expr, stack, proposition)

        # Combine adjacent dependent variables whose domains render identically:
        # ``∀ x y : X`` becomes ``for every x and y: X``.
        names: list[tuple[str, Expr]] = [(name, expr)]
        extended_stack = stack + [binder]
        tail = body
        domain_text = _join(self._render(domain, stack))
        while tail.tag == "forall" and str(tail.data.get("binder_info")) != "instImplicit":
            next_domain = tail.child("domain")
            next_body = tail.child("body")
            if next_domain.tag == "sort" or not _occurs(next_body):
                break
            if _join(self._render(next_domain, extended_stack)) != domain_text:
                break
            next_name = display_binder_name(str(tail.data.get("binder_name", "_")), len(extended_stack))
            names.append((next_name, tail))
            extended_stack.append(_Binder(next_name, str(tail.data.get("binder_info", "default")), tail.path))
            tail = next_body

        name_tokens: list[Token] = []
        for index, (item_name, item_expr) in enumerate(names):
            if index:
                if len(names) > 2:
                    name_tokens.append(_punct(",", item_expr))
                if index == len(names) - 1:
                    name_tokens.append(_word("and", item_expr))
            name_tokens.append(_token("identifier", tex_identifier(item_name), item_expr, normalized=normalize_identifier(item_name), source=str(item_expr.data.get("binder_name", item_name))))
        return [
            _word("for every", expr), *name_tokens,
            _punct(":", expr), *self._render(domain, stack), _punct(",", expr),
            *self._render(tail, extended_stack, proposition),
        ]

    def _sort_telescope(self, expr: Expr, stack: list[_Binder], proposition: bool) -> list[Token]:
        """Merge adjacent universe binders and retain their class constraints."""
        groups: list[tuple[str, list[tuple[str, Expr]]]] = []
        constraints: list[tuple[Expr, list[_Binder]]] = []
        extended_stack = list(stack)
        tail = expr

        while tail.tag == "forall":
            info = str(tail.data.get("binder_info", "default"))
            domain = tail.child("domain")
            body = tail.child("body")
            name = display_binder_name(str(tail.data.get("binder_name", "_")), len(extended_stack))
            binder = _Binder(name, info, tail.path)
            if info == "instImplicit":
                constraints.append((domain, list(extended_stack)))
                extended_stack.append(binder)
                tail = body
                continue
            if domain.tag != "sort" or not _occurs(body):
                break
            label = _sort_label(domain.data.get("level"))
            if groups and groups[-1][0] == label:
                groups[-1][1].append((name, tail))
            else:
                groups.append((label, [(name, tail)]))
            extended_stack.append(binder)
            tail = body

        tokens: list[Token] = []
        for group_index, (label, names) in enumerate(groups):
            if group_index:
                tokens.append(_word(f"and {label}s" if len(names) > 1 else f"and {label}", names[0][1]))
            else:
                tokens.append(_word(f"for all {label}s" if len(names) > 1 else f"for every {label}", names[0][1]))
            for name_index, (name, node) in enumerate(names):
                if name_index:
                    if len(names) > 2:
                        tokens.append(_punct(",", node))
                    if name_index == len(names) - 1:
                        tokens.append(_word("and", node))
                tokens.append(_token("identifier", tex_identifier(name), node, normalized=normalize_identifier(name), source=str(node.data.get("binder_name", name))))

        if constraints:
            tokens.append(_word("with", constraints[0][0]))
            for index, (constraint, constraint_stack) in enumerate(constraints):
                if index:
                    tokens.append(_word("and", constraint))
                tokens.extend(self._render(constraint, constraint_stack))
        tokens.append(_punct(",", expr))
        tokens.extend(self._render(tail, extended_stack, proposition))
        return tokens


def render_expr(record: Expr | dict[str, Any], *, declaration_kind: str | None = None) -> RenderResult:
    """Parse (if necessary) and render one expression record."""
    expr = record if isinstance(record, Expr) else parse_expr(record)
    return Renderer(declaration_kind).render(expr)
