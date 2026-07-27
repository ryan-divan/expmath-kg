"""Tokenizer for Lean 4 declaration signatures.

Only the surface *statement* is tokenized here -- the elaborated term is handled
by :mod:`nlfl.fl.telescope`. The statement is what a human reads, so it keeps the
author's notation (``‖·‖``, ``∑``, ``𝓝``) and variable names, and it is the only
place we can tell which binders were actually written down as opposed to
inherited from a section ``variable`` line.

Lean's syntax is user-extensible, so a complete parser is not attainable outside
Lean itself. The tokenizer is therefore deliberately permissive: anything it
cannot classify becomes an ``OTHER`` token rather than an error, and the parser
above it reports coverage instead of pretending to completeness.

Usage:
    from nlfl.fl import lex
    tokens = lex.tokenize("lemma foo {x : N} : x <= x")
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

# Declaration keywords that can open a signature.
DECL_KEYWORDS = frozenset({
    "theorem", "lemma", "def", "abbrev", "instance", "structure", "class",
    "inductive", "axiom", "opaque", "example", "noncomputable",
})

# Modifiers and attribute-like prefixes that may precede the keyword. Measured
# against the corpus: @[simp] (13), noncomputable (12), omit [...] in (10+),
# protected (5), set_option ... in (7).
MODIFIER_KEYWORDS = frozenset({
    "private", "protected", "noncomputable", "nonrec", "partial", "unsafe",
    "scoped", "local", "@[simp]",
})

# Words that act as term-level keywords rather than identifiers.
TERM_KEYWORDS = frozenset({
    "fun", "let", "if", "then", "else", "match", "with", "do", "in",
    "have", "show", "from", "by", "at", "this",
})

OPEN_DELIMS = {"(": ")", "{": "}", "[": "]", "⟨": "⟩", "⦃": "⦄", "⌊": "⌋", "⌈": "⌉"}
CLOSE_DELIMS = {value: key for key, value in OPEN_DELIMS.items()}

# Fenced notations whose opener and closer are the same glyph, so nesting has to
# be tracked by parity rather than by a stack.
FENCE_GLYPHS = {"‖", "|", "‹", "›"}

# Notation that reads as one identifier despite containing operator glyphs.
# `ℝ≥0∞` is ENNReal; splitting it on the `≥` produced a nonsense relation, and
# ENNReal is one of the most frequent constants in this corpus.
NOTATION_IDENTS = ("ℝ≥0∞", "ℝ≥0", "ℚ≥0", "ℕ∞", "ℤ≥0")

# Multi-character operators, longest first so that greedy matching is correct.
MULTI_CHAR_OPS = (
    "∃!", ":=", "=>", "<->", "->", "<=", ">=", "==", "!=", "≠", "∘",
    "…", "..", "⁻¹", "∫⁻", "//", "≫", "≪",
    # Measure-qualified and filter-qualified quantifiers, and the unconditional
    # sum/product. Each is one notation token, not a quantifier plus a letter.
    "∀ᵐ", "∃ᵐ", "∀ᶠ", "∃ᶠ", "∑'", "∏'",
    # Set.image (`f '' s`) and Set.preimage (`f ⁻¹' s`). Without these the
    # doubled apostrophe lexes as two stray quote characters.
    "''", "⁻¹'", "×ˢ",
)

SINGLE_CHAR_OPS = frozenset(
    "=<>≤≥≠∈∉⊆⊂⊇⊃∣∤≃≅≈∼~+-*/^·∧∨¬→↔←↦∀∃λΣ∑∏∫⋃⋂∪∩\\,:;.!?|‖⁻°†"
    "#×∂⨆⨅⊔⊓↑⇑@·"
)

_SUBSCRIPTS = "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ"
_SUPERSCRIPTS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾"


@dataclass(frozen=True)
class Token:
    """One lexical token with its span in the source statement."""

    kind: str  # IDENT | NUM | OP | OPEN | CLOSE | FENCE | KEYWORD | OTHER
    text: str
    start: int
    end: int

    def is_op(self, *texts: str) -> bool:
        return self.kind == "OP" and self.text in texts


def _is_ident_start(char: str) -> bool:
    if char.isalpha() or char == "_":
        return True
    # Greek, blackboard bold, script letters and similar are ordinary identifier
    # characters in Lean (`𝓝`, `ε`, `𝕜`), and appear constantly in this corpus.
    return char.isalpha() or (not char.isascii() and char.isprintable()
                              and char not in SINGLE_CHAR_OPS
                              and char not in OPEN_DELIMS
                              and char not in CLOSE_DELIMS
                              and char not in FENCE_GLYPHS)


def _is_ident_continue(char: str) -> bool:
    if char.isalnum() or char in "_'!?":
        return True
    if char in _SUBSCRIPTS or char in _SUPERSCRIPTS:
        return True
    return _is_ident_start(char)


def tokenize(text: str) -> tuple[Token, ...]:
    """Split a Lean statement into tokens, never raising on unknown input."""
    return tuple(_scan(text))


def _scan(text: str) -> Iterator[Token]:
    index = 0
    length = len(text)
    while index < length:
        char = text[index]

        if char.isspace():
            index += 1
            continue

        # Comments: `--` to end of line, `/- ... -/` possibly nested.
        if text.startswith("--", index):
            end = text.find("\n", index)
            index = length if end == -1 else end + 1
            continue
        if text.startswith("/-", index):
            depth = 1
            cursor = index + 2
            while cursor < length and depth:
                if text.startswith("/-", cursor):
                    depth += 1
                    cursor += 2
                elif text.startswith("-/", cursor):
                    depth -= 1
                    cursor += 2
                else:
                    cursor += 1
            index = cursor
            continue

        # Attribute blocks are a single token so the parser can skip them whole.
        if text.startswith("@[", index):
            end = text.find("]", index)
            end = length if end == -1 else end + 1
            yield Token("OTHER", text[index:end], index, end)
            index = end
            continue

        # French-quoted identifiers: «any thing».
        if char == "«":
            end = text.find("»", index)
            end = length if end == -1 else end + 1
            yield Token("IDENT", text[index:end], index, end)
            index = end
            continue

        if char == '"':
            cursor = index + 1
            while cursor < length and text[cursor] != '"':
                cursor += 2 if text[cursor] == "\\" else 1
            cursor = min(cursor + 1, length)
            yield Token("OTHER", text[index:cursor], index, cursor)
            index = cursor
            continue

        if char.isdigit():
            cursor = index
            while cursor < length and (text[cursor].isdigit() or text[cursor] == "."):
                # Do not swallow a trailing dot used as a projection.
                if text[cursor] == "." and not (
                    cursor + 1 < length and text[cursor + 1].isdigit()
                ):
                    break
                cursor += 1
            yield Token("NUM", text[index:cursor], index, cursor)
            index = cursor
            continue

        notation = next(
            (word for word in NOTATION_IDENTS if text.startswith(word, index)), None
        )
        if notation is not None:
            yield Token("IDENT", notation, index, index + len(notation))
            index += len(notation)
            continue

        matched = next(
            (op for op in MULTI_CHAR_OPS if text.startswith(op, index)), None
        )
        if matched is not None:
            yield Token("OP", matched, index, index + len(matched))
            index += len(matched)
            continue

        if char in OPEN_DELIMS:
            yield Token("OPEN", char, index, index + 1)
            index += 1
            continue
        if char in CLOSE_DELIMS:
            yield Token("CLOSE", char, index, index + 1)
            index += 1
            continue
        if char in FENCE_GLYPHS:
            yield Token("FENCE", char, index, index + 1)
            index += 1
            continue

        if _is_ident_start(char) and char not in SINGLE_CHAR_OPS:
            cursor = index + 1
            while cursor < length:
                if _is_ident_continue(text[cursor]):
                    cursor += 1
                    continue
                # A dot continues the identifier only when a name follows it,
                # so `Set.univ` is one token but `(f x).1` is not.
                if (text[cursor] == "." and cursor + 1 < length
                        and _is_ident_start(text[cursor + 1])):
                    cursor += 2
                    continue
                break
            word = text[index:cursor]
            kind = "KEYWORD" if word in DECL_KEYWORDS or word in TERM_KEYWORDS else "IDENT"
            yield Token(kind, word, index, cursor)
            index = cursor
            continue

        if char in SINGLE_CHAR_OPS:
            yield Token("OP", char, index, index + 1)
            index += 1
            continue

        yield Token("OTHER", char, index, index + 1)
        index += 1


def find_top_level(
    tokens: tuple[Token, ...], *, ops: frozenset[str], start: int = 0
) -> int:
    """Index of the first token in ``ops`` at bracket depth zero, or -1.

    Used to find the colon that separates a signature from its goal, and the
    commas that separate binder groups, without being fooled by nesting.
    """
    depth = 0
    fences: dict[str, int] = {}
    for position in range(start, len(tokens)):
        token = tokens[position]
        if token.kind == "OPEN":
            depth += 1
        elif token.kind == "CLOSE":
            depth -= 1
        elif token.kind == "FENCE":
            fences[token.text] = fences.get(token.text, 0) ^ 1
        elif depth == 0 and not any(fences.values()) and token.text in ops:
            return position
    return -1
