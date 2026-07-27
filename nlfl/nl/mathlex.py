"""Parse a LaTeX formula into the shared IR.

The point of this module is that it reduces ``\\leq`` to exactly the canonical
symbol ``Le`` that the Lean side reaches from ``LE.le``. Without that shared
target, comparing the two languages is comparing character strings.

Variable naming is handled by inverting the tables in
``informalization/latex.py``, which already maps Unicode Lean identifiers to TeX
(``γ₁`` to ``\\gamma_{1}``). Running it backwards means the Lean binder ``γ₁`` and
the LaTeX variable ``\\gamma_1`` produce the same IR name, which is what makes
variable-overlap comparison meaningful at all.

Usage:
    from nlfl.nl import mathlex
    mathlex.parse(r"\\forall n \\in \\mathbb{N}, \\|x_n\\| \\le M")
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from informalization.latex import GREEK

from .. import ir, vocab
from ..ir import Node

# Inverse of the Unicode-to-TeX Greek table, so `\gamma` and `γ` agree.
_TEX_TO_UNICODE = {tex.lstrip("\\"): char for char, tex in GREEK.items()}

# Wrappers that carry a style rather than content. `\mathbb{N}` must survive as a
# unit because it is a canonical constant, so styled *single letters* are folded
# back into their Unicode form and looked up, while styled words are unwrapped.
_STYLE_MACROS = frozenset({
    "mathbb", "mathbf", "mathcal", "mathfrak", "mathrm", "mathsf", "mathtt",
    "mathit", "boldsymbol", "bm", "operatorname", "text", "textrm", "textit",
    "textbf", "mbox", "textnormal", "mathopen", "mathclose",
})

# Macros that only affect layout.
_LAYOUT_MACROS = frozenset({
    "left", "right", "big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl",
    "Bigr", "biggl", "biggr", "!", ",", ";", ":", "quad", "qquad", "ldots",
    "cdots", "dots", "vdots", "ddots", "displaystyle", "textstyle", "limits",
    "nolimits", "hspace", "vspace", "phantom", "label", "notag", "nonumber",
    # Cross-references and list markup: provenance, not mathematics. Counting
    # them as unresolved symbols would understate real coverage.
    "ref", "Cref", "cref", "eqref", "autoref", "pageref", "cite", "citep",
    "item", "lean", "leanok", "uses", "footnote", "textt", "protect",
    # Verbatim and spacing wrappers: their argument is content, the macro is not.
    "texttt", "verb", "textsc", "textsf", "underline", "centering", "par",
    "bullet", "cdot",
})

# Fenced delimiters whose opener and closer are the same macro or glyph.
_FENCES = {
    r"\|": "Norm", r"\Vert": "Norm", r"\lVert": "Norm", r"\rVert": "Norm",
    "|": "Abs", r"\vert": "Abs", r"\lvert": "Abs", r"\rvert": "Abs",
}

_INFIX_PRECEDENCE = {
    "Iff": 20, "Implies": 25, "Or": 30, "And": 35,
    "Eq": 50, "Ne": 50, "Le": 50, "Lt": 50, "Ge": 50, "Gt": 50,
    "Mem": 50, "NotMem": 50, "Subset": 50, "Ssubset": 50, "Dvd": 50,
    "Equiv": 50, "Approx": 50,
    "Union": 65, "SDiff": 65, "Add": 65, "Sub": 65,
    "Inter": 70, "Mul": 70, "Div": 70, "ProdType": 60,
    "Sup": 68, "Inf": 69, "Comp": 72, "Pow": 75,
}
_RIGHT_ASSOCIATIVE = frozenset({"Implies", "Pow"})
_BIG_OPERATORS = frozenset({"Sum", "Prod", "BigUnion", "BigInter", "Integral",
                            "BigSup", "BigInf", "Limit"})

# Named functions and decorations that appear as bare macros. Each maps to an
# operator label so it participates in symbol overlap instead of counting as
# unresolved. Frequencies measured over the corpus: \log 149, \sup 63, \bar 61.
_NAMED_MACROS = {
    "log": "Log", "ln": "Log", "exp": "Exp", "sin": "Sin", "cos": "Cos",
    "tan": "Tan", "min": "Inf", "max": "Sup", "sup": "BigSup", "inf": "BigInf",
    "limsup": "BigSup", "liminf": "BigInf", "lim": "Limit", "det": "Det",
    "dim": "Dim", "deg": "Deg", "gcd": "Gcd", "lcm": "Lcm", "arg": "Arg",
    "Re": "Re", "Im": "Im", "bar": "Closure", "overline": "Closure",
    "hat": "Hat", "tilde": "Tilde", "widehat": "Hat", "widetilde": "Tilde",
    "dot": "Dot", "vec": "Vec", "prime": "Prime", "circ": "Comp",
}

# Delimiters and constants written as escaped glyphs.
_ESCAPED_GLYPHS = {"{": "Group", "}": "Group"}
_APPLICATION = 1000

# Operators that may open a term: unary minus/plus, and set complement.
_PREFIX = {"Sub": ("Neg", 75), "Add": ("Pos", 75), "Not": ("Not", 40),
           "Mul": ("Star", 70)}

# Angle brackets and similar paired delimiters that are not same-glyph fences.
# Asymptotic and tensor notation that maps onto symbols already in the table.
_MACRO_ALIASES = {
    "lesssim": "Le", "gtrsim": "Ge", "ll": "Lt", "gg": "Gt",
    "leqq": "Le", "geqq": "Ge", "coloneqq": "Eq", "eqqcolon": "Eq",
    "doteq": "Eq", "equiv": "Eq", "asymp": "Approx", "backsim": "Approx",
    "otimes": "Mul", "oplus": "Add", "times": "Mul", "div": "Div",
    "sqsubseteq": "Subset", "supseteq": "Subset", "supset": "Subset",
    "notni": "NotMem", "ni": "Mem", "land": "And", "lor": "Or",
}

_PAIRED = {
    r"\langle": r"\rangle", r"\lceil": r"\rceil", r"\lfloor": r"\rfloor",
    r"\lbrace": r"\rbrace", r"\lbrack": r"\rbrack",
}

# A macro of the shape `\fp`, `\mfa`, `\scI` is a project-local `\newcommand`.
# The preprocessing stage is meant to expand these; when it has not run they are
# opaque notation rather than a gap in this table, so they are counted separately
# from genuinely unresolved symbols.
_USER_MACRO_MAX_LEN = 4


class MathParseError(ValueError):
    """Raised when a formula cannot be accounted for."""


@dataclass(frozen=True)
class MathToken:
    kind: str  # MACRO | IDENT | NUM | OP | OPEN | CLOSE | BRACE_OPEN | BRACE_CLOSE
    text: str
    start: int
    end: int


_TOKEN_RE = re.compile(
    r"(?P<macro>\\[A-Za-z]+\*?|\\[|\\]|\\\||\\\{|\\\}|\\,|\\;|\\:|\\!)"
    r"|(?P<num>\d+(?:\.\d+)?)"
    r"|(?P<brace_open>\{)|(?P<brace_close>\})"
    r"|(?P<open>[(\[])|(?P<close>[)\]])"
    r"|(?P<ident>[A-Za-z]|[^\s\x00-\x7F])"
    r"|(?P<op>[^\s])"
)


def tokenize(formula: str) -> tuple[MathToken, ...]:
    """Split a formula into tokens, never raising."""
    tokens: list[MathToken] = []
    for match in _TOKEN_RE.finditer(formula):
        kind = match.lastgroup
        text = match.group()
        if kind == "macro" and text.lstrip("\\") in _LAYOUT_MACROS:
            continue
        tokens.append(MathToken(kind.upper(), text, match.start(), match.end()))
    return tuple(tokens)


def _canonical(text: str) -> str | None:
    """Canonical symbol for a macro, glyph or ASCII operator."""
    direct = vocab.from_latex(text) or vocab.from_glyph(text)
    if direct is not None:
        return direct
    return _MACRO_ALIASES.get(text.lstrip("\\"))


def normalize_name(text: str) -> str:
    """Canonical variable name shared with the Lean side.

    ``\\gamma`` becomes ``γ`` so it matches a Lean binder written ``γ``, and
    subscripts are flattened to ``_1`` form so ``x_n`` and ``xₙ`` agree.
    """
    name = text.strip()
    if name.startswith("\\"):
        stripped = name.lstrip("\\")
        return _TEX_TO_UNICODE.get(stripped, stripped)
    return name


class _Parser:
    def __init__(self, tokens: tuple[MathToken, ...], src: str, offset: int) -> None:
        self.tokens = tokens
        self.src = src
        self.offset = offset
        self.position = 0
        self.fences: list[str] = []
        self.stats: dict[str, int] = {"unknown": 0, "user_macros": 0}

    def peek(self, ahead: int = 0) -> MathToken | None:
        index = self.position + ahead
        return self.tokens[index] if index < len(self.tokens) else None

    def next(self) -> MathToken:
        token = self.peek()
        if token is None:
            raise MathParseError("unexpected end of formula")
        self.position += 1
        return token

    def at_end(self) -> bool:
        return self.peek() is None

    def anchor(self, token: MathToken) -> str:
        return f"{self.offset + token.start}:{self.offset + token.end}"

    # -- entry -------------------------------------------------------------

    def parse(self) -> Node:
        if not self.tokens:
            return Node("Hole", "", (), src=self.src)
        parts = [self.parse_expression(0)]
        # A formula may be a comma-separated run ("for all k, x_k > 0"); each
        # piece is kept so nothing silently disappears.
        while self.peek() is not None and self.peek().text in {",", ";"}:
            self.next()
            if self.peek() is None:
                break
            parts.append(self.parse_expression(0))
        while self.peek() is not None:
            # Trailing junk is recorded rather than raising: blueprint formulas
            # are hand-written and frequently unbalanced.
            self.stats["unknown"] += 1
            self.next()
        if len(parts) == 1:
            return parts[0]
        return Node("Group", "", tuple(parts), src=self.src)

    def parse_expression(self, minimum: int) -> Node:
        left = self.parse_atom()
        while True:
            token = self.peek()
            if token is None or token.text in {",", ";"}:
                break
            if token.kind in {"CLOSE", "BRACE_CLOSE"}:
                break
            if token.text in self.fences:
                break

            canonical = _canonical(token.text)
            precedence = _INFIX_PRECEDENCE.get(canonical or "")
            if canonical is not None and precedence is not None:
                if precedence < minimum:
                    break
                self.next()
                following = precedence if canonical in _RIGHT_ASSOCIATIVE else precedence + 1
                right = self.parse_expression(following)
                left = self._combine(canonical, left, right, token)
                continue

            if token.text in {"^", "_"}:
                self.next()
                script = self.parse_atom()
                label = "Pow" if token.text == "^" else "Sub_script"
                if token.text == "_":
                    # A subscript on a variable is part of its name, not an
                    # operation: `x_n` is one entity.
                    left = self._subscript(left, script)
                else:
                    left = Node("Op", label, (left, script), src=self.src,
                                anchor=self.anchor(token))
                continue

            if _APPLICATION < minimum or not self._starts_atom(token):
                break
            argument = self.parse_expression(_APPLICATION + 1)
            left = Node("App", "", (left, argument), src=self.src, anchor=left.anchor)
        return left

    def _subscript(self, base: Node, script: Node) -> Node:
        if base.kind == "Var":
            suffix = script.label or ""
            return Node("Var", f"{base.label}_{suffix}" if suffix else base.label,
                        (), src=base.src, anchor=base.anchor)
        return Node("Op", "Index", (base, script), src=self.src, anchor=base.anchor)

    def _combine(self, canonical: str, left: Node, right: Node,
                 token: MathToken) -> Node:
        anchor = self.anchor(token)
        if canonical in ir.CONNECTIVE_KINDS:
            return Node(canonical, "", (left, right), src=self.src, anchor=anchor)
        symbol = vocab.BY_NAME[canonical]
        kind = "Rel" if symbol.category == "relation" else "Op"
        return Node(kind, canonical, (left, right), src=self.src, anchor=anchor)

    def _starts_atom(self, token: MathToken) -> bool:
        if token.kind in {"IDENT", "NUM", "OPEN", "BRACE_OPEN"}:
            return True
        if token.kind == "MACRO":
            return _canonical(token.text) is None or \
                _canonical(token.text) not in _INFIX_PRECEDENCE
        return False

    # -- atoms -------------------------------------------------------------

    def parse_atom(self) -> Node:
        token = self.peek()
        if token is None:
            self.stats["unknown"] += 1
            return Node("Hole", "", (), src=self.src)
        anchor = self.anchor(token)

        if token.kind in {"OPEN", "BRACE_OPEN"}:
            self.next()
            closer = {"(": ")", "[": "]", "{": "}"}[token.text]
            if self.peek() is not None and self.peek().text == closer:
                self.next()
                return Node("Group", "", (), src=self.src, anchor=anchor)
            if self.at_end():
                return Node("Hole", "", (), src=self.src, anchor=anchor)
            parts = [self.parse_expression(0)]
            while self.peek() is not None and self.peek().text in {",", ";"}:
                self.next()
                if self.peek() is not None and self.peek().text == closer:
                    break
                parts.append(self.parse_expression(0))
            if self.peek() is not None and self.peek().text == closer:
                self.next()
            if len(parts) == 1:
                return parts[0]
            return Node("Group", "", tuple(parts), src=self.src, anchor=anchor)

        if token.text in _FENCES and token.text not in self.fences:
            self.next()
            if self.at_end():
                # A lone `\vert` with nothing after it: hand-written blueprint
                # math is often unbalanced, and losing the whole statement over
                # one stray delimiter would be worse than recording a hole.
                self.stats["unknown"] += 1
                return Node("Hole", "", (), src=self.src, anchor=anchor)
            self.fences.append(token.text)
            try:
                inner = self.parse_expression(0)
            finally:
                self.fences.pop()
            if self.peek() is not None and self.peek().text == token.text:
                self.next()
            return Node("Op", _FENCES[token.text], (inner,), src=self.src,
                        anchor=anchor)

        if token.kind == "NUM":
            self.next()
            return Node("Lit", token.text, (), src=self.src, anchor=anchor)

        if token.kind == "MACRO":
            return self.parse_macro()

        prefix = _PREFIX.get(_canonical(token.text) or "")
        if prefix is not None:
            label, precedence = prefix
            self.next()
            if self.at_end():
                return Node("Hole", "", (), src=self.src, anchor=anchor)
            operand = self.parse_expression(precedence)
            if label in {"Pos", "Star"}:
                return operand
            if label == "Not":
                return Node("Not", "", (operand,), src=self.src, anchor=anchor)
            return Node("Op", "Neg", (operand,), src=self.src, anchor=anchor)

        if token.kind == "IDENT":
            self.next()
            canonical = _canonical(token.text)
            if canonical is not None:
                return self._leaf(canonical, anchor)
            return Node("Var", normalize_name(token.text), (), src=self.src,
                        anchor=anchor)

        if token.kind in {"CLOSE", "BRACE_CLOSE"} or token.text == "\\":
            # An orphaned closer or a line break: punctuation left over from
            # hand-written LaTeX, carrying no mathematical content.
            self.next()
            return Node("Hole", "", (), src=self.src, anchor=anchor)

        # A stray operator in atom position: record and treat as a hole so the
        # rest of the formula still parses.
        self.next()
        self.stats["unknown"] += 1
        return Node("Unknown", token.text, (), src=self.src, anchor=anchor)

    def _leaf(self, canonical: str, anchor: str) -> Node:
        symbol = vocab.BY_NAME[canonical]
        if canonical in ir.CONNECTIVE_KINDS:
            return Node(canonical, "", (), src=self.src, anchor=anchor)
        kind = {"relation": "Rel", "constant": "Const"}.get(symbol.category, "Op")
        return Node(kind, canonical, (), src=self.src, anchor=anchor)

    def parse_macro(self) -> Node:
        if self.peek() is not None and self.peek().text in self.fences:
            # The current fence's closer reached in atom position: an empty or
            # already-consumed body.
            return Node("Hole", "", (), src=self.src, anchor=self.anchor(self.peek()))
        token = self.next()
        name = token.text.lstrip("\\")
        anchor = self.anchor(token)

        if name in {"frac", "dfrac", "tfrac"}:
            numerator = self.parse_atom()
            denominator = self.parse_atom()
            return Node("Op", "Div", (numerator, denominator), src=self.src,
                        anchor=anchor)

        if name in {"sqrt"}:
            return Node("Op", "Pow", (self.parse_atom(),), src=self.src,
                        anchor=anchor)

        if token.text in _PAIRED:
            closer = _PAIRED[token.text]
            inner = Node("Hole", "", (), src=self.src, anchor=anchor)
            if not self.at_end():
                inner = self.parse_expression(0)
            if self.peek() is not None and self.peek().text == closer:
                self.next()
            label = "Inner" if token.text == r"\langle" else "Group"
            return Node("Op", label, (inner,), src=self.src, anchor=anchor)

        if token.text in {r"\rangle", r"\rceil", r"\rfloor", r"\rbrace", r"\rbrack"}:
            # An orphaned closer: the opener was in a different math span.
            return Node("Hole", "", (), src=self.src, anchor=anchor)

        if name in _NAMED_MACROS:
            label = _NAMED_MACROS[name]
            # A decoration binds its argument; a named function applies to what
            # follows if anything does.
            if self.peek() is not None and self._starts_atom(self.peek()):
                return Node("Op", label, (self.parse_expression(_APPLICATION),),
                            src=self.src, anchor=anchor)
            return Node("Op", label, (), src=self.src, anchor=anchor)

        if name in {"{", "}"}:
            # An escaped brace is set-notation punctuation, not an operator.
            return Node("Group", "", (), src=self.src, anchor=anchor)

        if name in _STYLE_MACROS:
            inner = self.parse_atom()
            # `\mathbb{N}` is a canonical constant; a styled multi-letter word is
            # just an operator name.
            if inner.kind == "Var" and len(inner.label) == 1:
                combined = _canonical(f"\\{name}{{{inner.label}}}")
                if combined is not None:
                    return self._leaf(combined, anchor)
            return inner

        # A Greek letter is a variable, not an operator. Folding it to the same
        # Unicode character the Lean side uses is what lets `\gamma` in prose
        # match a Lean binder written `γ`.
        if name in _TEX_TO_UNICODE:
            return Node("Var", _TEX_TO_UNICODE[name], (), src=self.src, anchor=anchor)

        canonical = _canonical(token.text)
        if canonical is None:
            if len(name) <= _USER_MACRO_MAX_LEN and not name.isupper():
                # An unexpanded project-local macro. Recorded as an Unknown for
                # visibility, but marked so grounding refuses it: `\fT` matching
                # some short Lean constant would be coincidence, not meaning.
                self.stats["user_macros"] += 1
                return Node("Unknown", name, (), src=self.src, anchor=anchor,
                            attrs=(("opaque", "user_macro"),))
            self.stats["unknown"] += 1
            return Node("Unknown", name, (), src=self.src, anchor=anchor)

        if canonical in {"Forall", "Exists", "ExistsUnique"}:
            return self._quantifier(canonical, anchor)

        if canonical in _BIG_OPERATORS:
            return self._big_operator(canonical, anchor)

        if canonical in ir.CONNECTIVE_KINDS and canonical == "Not":
            return Node("Not", "", (self.parse_expression(40),), src=self.src,
                        anchor=anchor)

        return self._leaf(canonical, anchor)

    def _quantifier(self, canonical: str, anchor: str) -> Node:
        """Parse ``\\forall n \\in \\mathbb{N}, body`` and bare ``\\forall n, body``."""
        variables: list[Node] = []
        while self.peek() is not None and self.peek().kind == "IDENT" and \
                _canonical(self.peek().text) is None:
            variables.append(self.parse_atom())
        domain: Node | None = None
        token = self.peek()
        if token is not None and _canonical(token.text) in {"Mem", "Subset", "Le", "Lt"}:
            operator = self.next()
            bound = self.parse_expression(51)
            subject = variables[-1] if variables else Node("Hole", "", (), src=self.src)
            domain = self._combine(_canonical(operator.text), subject, bound, operator)
        if self.peek() is not None and self.peek().text in {",", ".", ":"}:
            self.next()
        body = self.parse_expression(0) if self.peek() is not None else Node(
            "Hole", "", (), src=self.src)
        if domain is not None:
            body = Node("Implies", "", (domain, body), src=self.src) \
                if canonical == "Forall" else Node("And", "", (domain, body), src=self.src)
        for variable in reversed(variables or [Node("Hole", "", (), src=self.src)]):
            body = Node(canonical, variable.label if variable.kind == "Var" else "",
                        (Node("Hole", "", (), src=self.src), body),
                        src=self.src, anchor=anchor)
        return body

    def _big_operator(self, canonical: str, anchor: str) -> Node:
        """Parse ``\\sum_{m \\ge n} f(m)`` keeping the index constraint."""
        bounds: list[Node] = []
        while self.peek() is not None and self.peek().text in {"_", "^"}:
            self.next()
            bounds.append(self.parse_atom())
        body = self.parse_expression(_APPLICATION) if self.peek() is not None and \
            self._starts_atom(self.peek()) else Node("Hole", "", (), src=self.src)
        return Node("Op", canonical, (*bounds, body), src=self.src, anchor=anchor)


def parse(formula: str, *, src: str = "nl:math", offset: int = 0) -> Node:
    """Parse a LaTeX formula into the shared IR."""
    return _Parser(tokenize(formula), src, offset).parse()


def parse_with_stats(formula: str, *, src: str = "nl:math",
                     offset: int = 0) -> tuple[Node, dict[str, int]]:
    parser = _Parser(tokenize(formula), src, offset)
    tree = parser.parse()
    return tree, dict(parser.stats)
