"""Parse a Lean declaration signature into the shared IR.

This is the *surface* spine: it reads what the author wrote, so binder names and
notation survive as written. It complements :mod:`nlfl.fl.telescope`, which
supplies the binders that never appear in the source at all (58% of this corpus
uses at least one such section variable) and resolves identifiers to full
constant names.

Lean's grammar is user-extensible, so completeness is impossible outside Lean.
The parser therefore raises :class:`ParseError` with the offending span rather
than guessing, and :func:`parse_statement` reports coverage so the failure rate
is a measured number instead of an assumption.

Usage:
    from nlfl.fl import parse
    result = parse.parse_statement(props["statement"])
    result.signature.groups     # binder groups as written
    result.tree                 # ir.Node for the whole signature
    result.stated_names()       # names the author actually wrote down
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .. import ir, vocab
from ..ir import Node
from .lex import OPEN_DELIMS, Token, find_top_level, tokenize


class ParseError(ValueError):
    """Raised when the surface grammar cannot account for a span."""

    def __init__(self, message: str, token: Token | None = None) -> None:
        if token is not None:
            message = f"{message} at {token.start}:{token.end} ({token.text!r})"
        super().__init__(message)
        self.token = token


# ---------------------------------------------------------------------------
# Operator table
#
# Precedences follow Lean's own so that a surface parse groups the way a reader
# would. Only relative order matters for our purposes.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Infix:
    precedence: int
    right_associative: bool = False


INFIX: dict[str, _Infix] = {
    "↔": _Infix(20), "<->": _Infix(20),
    "→": _Infix(25, True), "->": _Infix(25, True),
    "∨": _Infix(30, True),
    "∧": _Infix(35, True),
    "=": _Infix(50), "≠": _Infix(50), "!=": _Infix(50), "==": _Infix(50),
    "<": _Infix(50), "≤": _Infix(50), "<=": _Infix(50),
    ">": _Infix(50), "≥": _Infix(50), ">=": _Infix(50),
    "∈": _Infix(50), "∉": _Infix(50),
    "⊆": _Infix(50), "⊂": _Infix(50), "⊇": _Infix(50), "⊃": _Infix(50),
    "∣": _Infix(50), "≃": _Infix(50), "≅": _Infix(50), "≈": _Infix(50),
    "∼": _Infix(50), "~": _Infix(50),
    "∪": _Infix(65), "\\": _Infix(65),
    "+": _Infix(65), "-": _Infix(65),
    "∩": _Infix(70),
    "×": _Infix(60),
    "⊔": _Infix(68), "⊓": _Infix(69),
    "∂": _Infix(15),
    "*": _Infix(70), "/": _Infix(70), "·": _Infix(70),
    "∘": _Infix(72),
    "''": _Infix(80), "⁻¹'": _Infix(80), "×ˢ": _Infix(60),
    "^": _Infix(75, True),
}

PREFIX_OPS = {"¬": 40, "-": 75, "#": 80}
POSTFIX_OPS = {"⁻¹"}
APPLICATION = 1024

BINDER_OPS = {
    "∀": "Forall", "∃": "Exists", "∃!": "ExistsUnique",
    "λ": "Lambda", "Σ": "Exists",
    # "for almost every" and "eventually" are still quantifiers; the measure or
    # filter they range over is captured as the binder domain.
    "∀ᵐ": "Forall", "∃ᵐ": "Exists", "∀ᶠ": "Forall", "∃ᶠ": "Exists",
}
BIG_OPS = {
    "∑": "Sum", "∏": "Prod", "⋃": "BigUnion", "⋂": "BigInter",
    "∫": "Integral", "∫⁻": "Integral", "⨆": "BigSup", "⨅": "BigInf",
    "∑'": "Sum", "∏'": "Prod",
}

# Coercion arrows change the type, not the content, so they are transparent --
# the same policy the telescope applies to `Nat.cast` and `DFunLike.coe`.
COERCION_PREFIXES = frozenset({"↑", "⇑"})

# Relations usable as binder predicates, i.e. `forall m < n, P` which desugars to
# `forall m, m < n -> P`.
BINDER_PREDICATE_OPS = frozenset({"∈", "∉", "<", "≤", ">", "≥", "⊆", "⊂", "≠", "in"})


# ---------------------------------------------------------------------------
# Signature structure
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BinderGroup:
    """One ``(x y : T)`` / ``{x : T}`` / ``[Inst T]`` group as written."""

    names: tuple[str, ...]
    info: str  # default | implicit | strictImplicit | instImplicit
    type_tokens: tuple[Token, ...]

    @property
    def is_instance(self) -> bool:
        return self.info == "instImplicit"


@dataclass(frozen=True)
class Signature:
    """The split form of a declaration signature."""

    keyword: str
    name: str
    groups: tuple[BinderGroup, ...]
    goal_tokens: tuple[Token, ...]
    modifiers: tuple[str, ...] = ()

    def stated_names(self) -> frozenset[str]:
        """Binder names the author wrote, as opposed to inherited ones."""
        return frozenset(name for group in self.groups for name in group.names)


@dataclass
class StatementParse:
    """Result of parsing a signature, including what could not be parsed."""

    signature: Signature
    tree: Node
    stats: dict[str, int] = field(default_factory=dict)

    def stated_names(self) -> frozenset[str]:
        return self.signature.stated_names()


_BINDER_DELIMS = {
    "(": "default", "{": "implicit", "[": "instImplicit", "⦃": "strictImplicit",
}


def strip_prefixes(tokens: tuple[Token, ...]) -> tuple[tuple[str, ...], tuple[Token, ...]]:
    """Drop attributes and modifiers that can precede the declaration keyword.

    Handles the forms measured in the corpus: ``@[simp]``, ``noncomputable``,
    ``protected``, and the ``omit [...] in`` / ``set_option ... in`` wrappers,
    which are separate commands glued onto the front of the statement text.
    """
    modifiers: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.kind == "OTHER" and token.text.startswith("@["):
            modifiers.append(token.text)
            index += 1
            continue
        if token.text in {"set_option", "omit", "open", "variable", "include"}:
            # These run up to a terminating `in`; everything before it belongs to
            # the wrapper command rather than to the declaration.
            terminator = index + 1
            depth = 0
            while terminator < len(tokens):
                current = tokens[terminator]
                if current.kind == "OPEN":
                    depth += 1
                elif current.kind == "CLOSE":
                    depth -= 1
                elif depth == 0 and current.text == "in":
                    break
                terminator += 1
            modifiers.append(token.text)
            index = terminator + 1
            continue
        if token.text in {"private", "protected", "noncomputable", "nonrec",
                          "partial", "unsafe", "scoped", "local"}:
            modifiers.append(token.text)
            index += 1
            continue
        break
    return tuple(modifiers), tokens[index:]


def statement_text(properties: dict[str, object]) -> str:
    """The best available surface text for a declaration.

    ``statement`` is preferred, but one whole source database in this corpus
    (``metriclearning``, 237 of 949 pairs) exports it empty while still carrying
    the full declaration in ``content``. Since ``content`` is the signature
    followed by the proof, and :func:`split_signature` already stops at the first
    top-level ``:=``, the fallback needs no separate proof stripping.
    """
    statement = str(properties.get("statement") or "").strip()
    if statement:
        return statement
    return str(properties.get("content") or "").strip()


def split_signature(statement: str) -> Signature:
    """Split a statement into keyword, name, binder groups and goal tokens."""
    modifiers, tokens = strip_prefixes(tokenize(statement))
    if not tokens:
        raise ParseError("empty statement")

    keyword = ""
    if tokens[0].kind == "KEYWORD":
        keyword = tokens[0].text
        tokens = tokens[1:]

    name = ""
    if tokens and tokens[0].kind == "IDENT":
        name = tokens[0].text
        tokens = tokens[1:]

    # The goal begins at the first top-level colon; everything before it is
    # binder groups. Definitions may instead go straight to `:=`, in which case
    # there is no goal to parse.
    colon = find_top_level(tokens, ops=frozenset({":"}))
    assign = find_top_level(tokens, ops=frozenset({":="}))
    if colon == -1 or (assign != -1 and assign < colon):
        binder_tokens, goal_tokens = tokens[:assign if assign != -1 else len(tokens)], ()
    else:
        binder_tokens, goal_tokens = tokens[:colon], tokens[colon + 1:]
        # A signature ends at `:=` (the value) or at `where` (a structure body).
        # Structure and class fields are not part of any goal.
        end = find_top_level(goal_tokens, ops=frozenset({":=", "where"}))
        if end != -1:
            goal_tokens = goal_tokens[:end]

    return Signature(keyword, name, _split_groups(binder_tokens),
                     goal_tokens, modifiers)


def _split_groups(tokens: tuple[Token, ...]) -> tuple[BinderGroup, ...]:
    """Break the pre-colon region into bracketed binder groups."""
    groups: list[BinderGroup] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        info = _BINDER_DELIMS.get(token.text) if token.kind == "OPEN" else None
        if info is None:
            index += 1
            continue
        depth = 0
        end = index
        while end < len(tokens):
            if tokens[end].kind == "OPEN":
                depth += 1
            elif tokens[end].kind == "CLOSE":
                depth -= 1
                if depth == 0:
                    break
            end += 1
        inner = tokens[index + 1:end]
        inner_colon = find_top_level(inner, ops=frozenset({":"}))
        if inner_colon == -1:
            names = tuple(t.text for t in inner if t.kind == "IDENT")
            type_tokens: tuple[Token, ...] = ()
        else:
            names = tuple(t.text for t in inner[:inner_colon] if t.kind == "IDENT")
            type_tokens = inner[inner_colon + 1:]
        if info == "instImplicit" and not names:
            # `[NormedAddCommGroup E]` names nothing; the whole content is the
            # constraint, which is the part we care about.
            type_tokens = inner
        groups.append(BinderGroup(names, info, type_tokens))
        index = end + 1
    return tuple(groups)


# ---------------------------------------------------------------------------
# Pratt parser over the term grammar
# ---------------------------------------------------------------------------


class _TermParser:
    def __init__(self, tokens: tuple[Token, ...], src: str) -> None:
        self.tokens = tokens
        self.src = src
        self.position = 0
        # Open same-glyph fences (norm bars, absolute value). Without this the
        # application rule treats a *closing* bar as the start of a new argument
        # and swallows it, which was the largest single source of parse failures.
        self.fences: list[str] = []
        self.stats: dict[str, int] = {"unknown_ops": 0, "holes": 0}

    # -- token helpers -----------------------------------------------------

    def peek(self, offset: int = 0) -> Token | None:
        index = self.position + offset
        return self.tokens[index] if index < len(self.tokens) else None

    def next(self) -> Token:
        token = self.peek()
        if token is None:
            raise ParseError("unexpected end of term")
        self.position += 1
        return token

    def expect(self, text: str) -> Token:
        token = self.peek()
        if token is None or token.text != text:
            raise ParseError(f"expected {text!r}", token)
        return self.next()

    def _anchor(self, token: Token) -> str:
        return f"{token.start}:{token.end}"

    # -- entry point -------------------------------------------------------

    def parse(self) -> Node:
        if not self.tokens:
            return Node("Hole", "", (), src=self.src)
        node = self.parse_term(0)
        if self.position < len(self.tokens):
            raise ParseError("trailing tokens", self.peek())
        return node

    def parse_term(self, min_precedence: int) -> Node:
        left = self.parse_prefix()
        while True:
            token = self.peek()
            if token is None:
                break

            if token.text in POSTFIX_OPS:
                self.next()
                left = Node("Op", "Inv", (left,), src=self.src,
                            anchor=self._anchor(token))
                continue

            # Projection: `(cw k n).weights` and `h.1`. Structure notation is
            # pervasive in this corpus, and treating the dot as an operator was
            # the single largest parse-failure mode.
            if token.text == "." and self.peek(1) is not None and \
                    self.peek(1).kind in {"IDENT", "NUM"}:
                self.next()
                field = self.next()
                left = Node("Op", f"proj.{field.text}", (left,), src=self.src,
                            anchor=self._anchor(token))
                continue

            infix = INFIX.get(token.text) if token.kind == "OP" else None
            if infix is not None:
                if infix.precedence < min_precedence:
                    break
                self.next()
                nxt = infix.precedence if infix.right_associative else infix.precedence + 1
                right = self.parse_term(nxt)
                left = self._binary(token, left, right)
                continue

            # Juxtaposition is application, the tightest binding form.
            if APPLICATION < min_precedence or not self._starts_term(token):
                break
            argument = self.parse_term(APPLICATION + 1)
            if left.kind == "App":
                left = Node("App", "", left.children + (argument,), src=self.src,
                            anchor=left.anchor)
            else:
                left = Node("App", "", (left, argument), src=self.src,
                            anchor=left.anchor)
        return left

    def _starts_term(self, token: Token) -> bool:
        if token.kind == "FENCE":
            return token.text not in self.fences
        if token.kind in {"IDENT", "NUM"}:
            return True
        if token.kind == "OPEN":
            return True
        if token.kind == "OP":
            return token.text in BINDER_OPS or token.text in BIG_OPS
        if token.kind == "KEYWORD":
            return token.text in {"fun", "let", "if"}
        return False

    def _binary(self, token: Token, left: Node, right: Node) -> Node:
        canonical = vocab.from_glyph(token.text) or vocab.from_latex(token.text)
        anchor = self._anchor(token)
        if canonical is None:
            self.stats["unknown_ops"] += 1
            return Node("Unknown", token.text, (left, right), src=self.src,
                        anchor=anchor)
        if canonical in ir.CONNECTIVE_KINDS:
            return Node(canonical, "", (left, right), src=self.src, anchor=anchor)
        symbol = vocab.BY_NAME[canonical]
        kind = "Rel" if symbol.category == "relation" else "Op"
        return Node(kind, canonical, (left, right), src=self.src, anchor=anchor)

    # -- prefix positions --------------------------------------------------

    def parse_prefix(self) -> Node:
        token = self.peek()
        if token is None:
            raise ParseError("unexpected end of term")
        anchor = self._anchor(token)

        if token.kind == "OP" and token.text in BINDER_OPS:
            return self.parse_binder(self.next(), BINDER_OPS[token.text])

        if token.kind == "KEYWORD" and token.text in {"fun", "λ"}:
            return self.parse_binder(self.next(), "Lambda")

        if token.kind == "KEYWORD" and token.text == "let":
            return self.parse_let(self.next())

        if token.kind == "OP" and token.text in BIG_OPS:
            return self.parse_big_operator(self.next(), BIG_OPS[token.text])

        # `@f` asks Lean to take every implicit argument explicitly. It changes
        # elaboration, not meaning, so the marker is dropped.
        if token.text == "@":
            self.next()
            return self.parse_prefix()

        if token.text in COERCION_PREFIXES:
            self.next()
            return self.parse_prefix()

        # A bare `⁻` appears where the superscript one has been absorbed into the
        # preceding identifier by the lexer; treat it as the inverse marker.
        if token.text == "⁻":
            self.next()
            if self.peek() is not None and self.peek().text in {"¹", "1"}:
                self.next()
            return Node("Op", "Inv", (self.parse_prefix(),), src=self.src,
                        anchor=anchor)

        if token.kind == "OP" and token.text in PREFIX_OPS:
            self.next()
            operand = self.parse_term(PREFIX_OPS[token.text])
            canonical = vocab.from_glyph(token.text)
            if canonical in ir.CONNECTIVE_KINDS:
                return Node(canonical, "", (operand,), src=self.src, anchor=anchor)
            return Node("Op", canonical or token.text, (operand,), src=self.src,
                        anchor=anchor)

        # `·` is the anonymous-section placeholder in `(· + 1)`. It stands for an
        # argument that has no name, which is exactly a hole.
        if token.text == "·":
            self.next()
            return Node("Hole", "", (), src=self.src, anchor=anchor)

        if token.kind == "FENCE":
            return self.parse_fence(self.next())

        if token.kind == "OPEN":
            return self.parse_bracket(self.next())

        if token.kind == "NUM":
            self.next()
            return Node("Lit", token.text, (), src=self.src, anchor=anchor)

        if token.kind == "IDENT":
            self.next()
            canonical = vocab.from_lean(token.text) or vocab.from_glyph(token.text)
            if canonical is not None:
                symbol = vocab.BY_NAME[canonical]
                kind = "Rel" if symbol.category == "relation" else (
                    "Const" if symbol.category == "constant" else "Op")
                return Node(kind, canonical, (), src=self.src, anchor=anchor)
            # A bare identifier is a variable here; the telescope pass decides
            # whether it is bound, and resolves constants to full names.
            return Node("Var", token.text, (), src=self.src, anchor=anchor)

        raise ParseError("no rule for token", token)

    def parse_binder(self, opener: Token, kind: str) -> Node:
        """Parse ``forall x y : T, body`` and its binder-predicate variants."""
        anchor = self._anchor(opener)
        items = self.parse_binder_items()
        if self.peek() is not None and self.peek().text in {",", "=>", "↦"}:
            self.next()
        body = self.parse_term(0)
        for name, domain, predicate in reversed(items):
            if predicate is not None:
                # `forall m < n, P` means `forall m, m < n -> P`.
                body = Node("Implies", "", (predicate, body), src=self.src)
            domain_node = domain or Node("Hole", "", (), src=self.src)
            if domain is None:
                self.stats["holes"] += 1
            body = Node(kind, name, (domain_node, body), src=self.src, anchor=anchor)
        return body

    def parse_binder_items(self) -> list[tuple[str, Node | None, Node | None]]:
        """Read binder names up to the body separator."""
        items: list[tuple[str, Node | None, Node | None]] = []
        while True:
            token = self.peek()
            if token is None or token.text in {",", "=>", "↦"}:
                break

            if token.kind == "OPEN" and token.text in _BINDER_DELIMS:
                self.next()
                names, domain = self.parse_bracketed_binder(token.text)
                for name in names:
                    items.append((name, domain, None))
                continue

            if token.kind != "IDENT":
                break

            names = []
            while self.peek() is not None and self.peek().kind == "IDENT":
                names.append(self.next().text)

            domain: Node | None = None
            predicate: Node | None = None
            nxt = self.peek()
            if nxt is not None and nxt.text == ":":
                self.next()
                domain = self.parse_term(15)
            elif nxt is not None and nxt.text in BINDER_PREDICATE_OPS:
                operator = self.next()
                bound = self.parse_term(51)
                subject = Node("Var", names[-1], (), src=self.src)
                predicate = self._binary(operator, subject, bound)
            elif nxt is not None and nxt.text == "∂":
                # `forall-ae x dmu, p`: the measure annotates the binder.
                self.next()
                domain = Node("Op", "WithMeasure",
                              (self.parse_term(APPLICATION + 1),), src=self.src)
            for index, name in enumerate(names):
                last = index == len(names) - 1
                items.append((name, domain, predicate if last else None))
        if not items:
            raise ParseError("binder without variables", self.peek())
        return items

    def parse_bracketed_binder(self, opener: str) -> tuple[tuple[str, ...], Node | None]:
        """Parse the inside of ``(x : T)`` within a binder list."""
        closer = OPEN_DELIMS.get(opener, ")")
        names: list[str] = []
        while self.peek() is not None and self.peek().kind == "IDENT":
            names.append(self.next().text)
        domain: Node | None = None
        if self.peek() is not None and self.peek().text == ":":
            self.next()
            domain = self.parse_term(0)
        while self.peek() is not None and self.peek().text != closer:
            self.next()
        if self.peek() is not None:
            self.next()
        if not names and domain is not None:
            # An instance binder such as `[Fact p]` introduces no name.
            return (), domain
        return tuple(names), domain

    def parse_let(self, opener: Token) -> Node:
        anchor = self._anchor(opener)
        name = self.next().text if self.peek() and self.peek().kind == "IDENT" else "_"
        declared: Node | None = None
        if self.peek() is not None and self.peek().text == ":":
            self.next()
            declared = self.parse_term(15)
        value: Node | None = None
        if self.peek() is not None and self.peek().text == ":=":
            self.next()
            value = self.parse_term(0)
        if self.peek() is not None and self.peek().text in {";", ","}:
            self.next()
        body = self.parse_term(0) if self.peek() is not None else Node(
            "Hole", "", (), src=self.src)
        children = tuple(c for c in (declared, value, body) if c is not None)
        return Node("Let", name, children, src=self.src, anchor=anchor)

    def parse_big_operator(self, opener: Token, canonical: str) -> Node:
        """Parse ``sum x in s, f x`` and bare ``sum f`` forms."""
        anchor = self._anchor(opener)
        save = self.position
        # Only the *binder list* is speculative: a big operator may be written
        # applicatively (`Sum f`) with no binders at all. Body errors must
        # propagate, or a genuine failure deep in the body would be silently
        # reported as a stray token far away from its cause.
        try:
            items = self.parse_binder_items()
        except ParseError:
            self.position = save
            operand = self.parse_term(APPLICATION + 1)
            return Node("Op", canonical, (operand,), src=self.src, anchor=anchor)

        if self.peek() is not None and self.peek().text in {",", "=>", "↦"}:
            self.next()
        body = self.parse_term(0)
        for name, domain, predicate in reversed(items):
            if predicate is not None:
                body = Node("And", "", (predicate, body), src=self.src)
            body = Node("Lambda", name,
                        (domain or Node("Hole", "", (), src=self.src), body),
                        src=self.src, anchor=anchor)
        return Node("Op", canonical, (body,), src=self.src, anchor=anchor)

    def parse_fence(self, opener: Token) -> Node:
        canonical = {"‖": "Norm", "|": "Abs"}.get(opener.text, "Abs")
        self.fences.append(opener.text)
        try:
            inner = self.parse_term(0)
        finally:
            self.fences.pop()
        closer = self.peek()
        if closer is None or closer.text != opener.text:
            raise ParseError(f"unclosed {opener.text!r}", closer)
        self.next()
        return Node("Op", canonical, (inner,), src=self.src,
                    anchor=self._anchor(opener))

    def parse_bracket(self, opener: Token) -> Node:
        closer = OPEN_DELIMS.get(opener.text)
        if closer is None:
            raise ParseError("unsupported bracket", opener)
        anchor = self._anchor(opener)

        if self.peek() is not None and self.peek().text == closer:
            self.next()
            return Node("Group", "", (), src=self.src, anchor=anchor)

        # Set-builder `{x | p}` and separation `{x ∈ s | p}`.
        if opener.text == "{":
            save = self.position
            builder = self._try_set_builder(closer, anchor)
            if builder is not None:
                return builder
            self.position = save

        parts = [self.parse_term(0)]

        # Type ascription `(e : T)`. Numerals in Lean are polymorphic, so authors
        # ascribe constantly (`(0 : R)`, `(eps i : ENNReal)`); this was the single
        # largest remaining parse-failure mode.
        if self.peek() is not None and self.peek().text == ":":
            self.next()
            ascribed = self.parse_term(0)
            found = self.peek()
            if found is None or found.text != closer:
                raise ParseError(f"expected {closer!r}", found)
            self.next()
            return Node("Ascribe", "", (parts[0], ascribed), src=self.src,
                        anchor=anchor)

        # `|` is a separator inside brackets (conditional expectation
        # `mu[X | F]`), not an absolute-value fence.
        while self.peek() is not None and self.peek().text in {",", ";", "|"}:
            self.next()
            if self.peek() is not None and self.peek().text == closer:
                break
            parts.append(self.parse_term(0))

        found = self.peek()
        if found is None or found.text != closer:
            raise ParseError(f"expected {closer!r}", found)
        self.next()

        if len(parts) == 1 and opener.text == "(":
            return parts[0]
        label = "Anon" if opener.text == "⟨" else ""
        return Node("Group", label, tuple(parts), src=self.src, anchor=anchor)

    def _try_set_builder(self, closer: str, anchor: str) -> Node | None:
        if self.peek() is None or self.peek().kind != "IDENT":
            return None
        try:
            name = self.next().text
            domain: Node | None = None
            guard: Node | None = None
            token = self.peek()
            if token is not None and token.text == ":":
                self.next()
                domain = self.parse_term(15)
            elif token is not None and token.text in BINDER_PREDICATE_OPS:
                operator = self.next()
                bound = self.parse_term(51)
                guard = self._binary(operator, Node("Var", name, (), src=self.src),
                                     bound)
            separator = self.peek()
            if separator is None or separator.text not in {"|", "//"}:
                return None
            self.next()
            predicate = self.parse_term(0)
            if guard is not None:
                predicate = Node("And", "", (guard, predicate), src=self.src)
            if self.peek() is None or self.peek().text != closer:
                return None
            self.next()
            inner = Node("Lambda", name,
                         (domain or Node("Hole", "", (), src=self.src), predicate),
                         src=self.src, anchor=anchor)
            label = "Subtype" if separator.text == "//" else "SetOf"
            return Node("Op", label, (inner,), src=self.src, anchor=anchor)
        except ParseError:
            return None


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def parse_term(tokens: tuple[Token, ...], *, src: str = "fl:statement") -> Node:
    """Parse a token run as a single term."""
    return _TermParser(tokens, src).parse()


def parse_statement(statement: str, *, src: str = "fl:statement") -> StatementParse:
    """Parse a full signature into one IR tree.

    Binder groups become ``Forall`` nodes (instance groups become ``TypeClass``
    conjuncts, matching the telescope's treatment) wrapped around the goal.
    """
    signature = split_signature(statement)
    parser = _TermParser(signature.goal_tokens, src)
    goal = parser.parse()
    stats = dict(parser.stats)

    body = goal
    for group in reversed(signature.groups):
        type_node: Node | None = None
        if group.type_tokens:
            try:
                type_node = parse_term(group.type_tokens, src=src)
            except ParseError:
                stats["unparsed_binder_types"] = stats.get("unparsed_binder_types", 0) + 1
                type_node = Node("Unknown", "", (), src=src)
        if group.is_instance:
            label = type_node.label if type_node is not None else ""
            children = type_node.children if type_node is not None else ()
            if type_node is not None and type_node.kind == "App" and type_node.children:
                head, *rest = type_node.children
                label, children = head.label, tuple(rest)
            body = Node("And", "", (
                Node("TypeClass", label, children, src=src), body), src=src)
            continue
        for name in reversed(group.names):
            body = Node("Forall", name,
                        (type_node or Node("Hole", "", (), src=src), body), src=src)

    stats["groups"] = len(signature.groups)
    stats["stated_names"] = len(signature.stated_names())
    return StatementParse(signature, body, stats)
