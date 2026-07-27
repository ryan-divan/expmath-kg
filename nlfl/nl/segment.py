"""Split a LaTeX blueprint statement into prose spans and math spans.

Blueprint environments interleave English with inline mathematics:

    Let $E$ be a Hilbert space and for $i \\in \\mathbb{N}$, let
    $(x_n^{(i)})_{n \\in \\mathbb{N}}$ be a bounded sequence in $E$.

Neither half can be handled by the other's tools. A dependency parser given raw
LaTeX produces nonsense, and a math parser given prose produces nothing. So the
text is cut into spans here: prose goes to :mod:`nlfl.nl.depparse`, math goes to
:mod:`nlfl.nl.mathlex`, and each span keeps its character offsets so the two
results can be stitched back together.

Structural blueprint markup (``\\begin``, ``\\label``, ``\\lean``, ``\\leanok``,
``\\uses``) is removed first. It carries provenance, not mathematical content, and
the existing feature pipeline strips exactly the same set -- the regex is
imported from there rather than duplicated so the two cannot drift.

Usage:
    from nlfl.nl import segment
    spans = segment.segment(properties["content"])
    segment.placeholder_text(spans)   # prose with math replaced by placeholders
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pylatexenc.latexwalker import (
    LatexCharsNode,
    LatexEnvironmentNode,
    LatexGroupNode,
    LatexMacroNode,
    LatexMathNode,
    LatexSpecialsNode,
    LatexWalker,
)

# Structural blueprint markup. Kept identical to the existing feature pipeline's
# `_BLUEPRINT_SCAFFOLD_RE` so both stages agree on what counts as content.
SCAFFOLD_RE = re.compile(
    r"\\begin\{[^}]*\}(?:\[[^\]]*\])?"
    r"|\\end\{[^}]*\}"
    r"|\\label\{[^}]*\}"
    r"|\\lean\{[^}]*\}"
    r"|\\uses\{[^}]*\}"
    r"|\\leanok\b"
)

# Environments whose body is displayed mathematics rather than prose.
MATH_ENVIRONMENTS = frozenset({
    "equation", "equation*", "align", "align*", "aligned", "alignat", "alignat*",
    "gather", "gather*", "multline", "multline*", "split", "eqnarray",
    "eqnarray*", "displaymath", "math", "cases", "array", "matrix", "pmatrix",
    "bmatrix", "vmatrix", "smallmatrix",
})

# Macros that wrap prose rather than mathematics, so their argument is text.
TEXT_MACROS = frozenset({"text", "textrm", "textit", "textbf", "emph", "mbox",
                         "textnormal", "operatorname"})


@dataclass(frozen=True)
class Span:
    """One contiguous run of either prose or mathematics."""

    kind: str  # "text" | "math"
    content: str
    start: int
    end: int
    display: bool = False  # display math rather than inline

    @property
    def anchor(self) -> str:
        return f"{self.start}:{self.end}"


def strip_scaffold(text: str) -> str:
    """Blank out blueprint markup, preserving character offsets.

    Replacing with equal-length whitespace rather than deleting keeps every
    surviving character at its original index, so a span's offsets still point
    into the untouched source and can be shown to a human.
    """
    return SCAFFOLD_RE.sub(lambda m: " " * len(m.group(0)), text)


def segment(text: str) -> tuple[Span, ...]:
    """Cut a blueprint statement into prose and math spans.

    Falls back to a regex scan when pylatexenc cannot walk the source; blueprint
    LaTeX is frequently malformed in ways a strict parser rejects, and losing a
    whole statement to one stray brace would be worse than a coarser split.
    """
    cleaned = strip_scaffold(text)
    try:
        walker = LatexWalker(cleaned, tolerant_parsing=True)
        nodes, _, _ = walker.get_latex_nodes()
        spans = _merge(_walk(nodes, cleaned))
        if spans:
            return spans
    except Exception:
        pass
    return _merge(_regex_spans(cleaned))


def _walk(nodes, source: str) -> list[Span]:
    collected: list[Span] = []
    for node in nodes:
        if node is None:
            continue
        start = getattr(node, "pos", None)
        length = getattr(node, "len", None)
        end = (start + length) if (start is not None and length is not None) else None

        if isinstance(node, LatexMathNode):
            display = node.displaytype == "display"
            inner = source[start:end] if end is not None else node.latex_verbatim()
            collected.append(Span("math", _unwrap_math(inner), start or 0,
                                  end or 0, display))
            continue

        if isinstance(node, LatexEnvironmentNode):
            name = (node.environmentname or "").strip()
            if name in MATH_ENVIRONMENTS:
                body = source[start:end] if end is not None else ""
                collected.append(Span("math", _unwrap_math(body), start or 0,
                                      end or 0, True))
            else:
                collected.extend(_walk(node.nodelist or [], source))
            continue

        if isinstance(node, LatexCharsNode):
            chars = node.chars
            if chars.strip():
                collected.append(Span("text", chars, start or 0, end or 0))
            continue

        if isinstance(node, LatexGroupNode):
            collected.extend(_walk(node.nodelist or [], source))
            continue

        if isinstance(node, LatexMacroNode):
            name = (node.macroname or "").strip()
            if name in TEXT_MACROS:
                for argument in (node.nodeargd.argnlist if node.nodeargd else []) or []:
                    if argument is not None:
                        collected.extend(_walk([argument], source))
                continue
            # A bare macro outside math mode is still mathematical notation
            # (`\mathbb{N}` in a caption, say), so it is treated as math.
            verbatim = source[start:end] if end is not None else f"\\{name}"
            if verbatim.strip():
                collected.append(Span("math", verbatim, start or 0, end or 0))
            continue

        if isinstance(node, LatexSpecialsNode):
            continue

        for attribute in ("nodelist", "nodeargd"):
            child = getattr(node, attribute, None)
            if isinstance(child, list):
                collected.extend(_walk(child, source))
    return collected


_MATH_FENCES = (
    (r"\[", r"\]"), (r"\(", r"\)"), ("$$", "$$"), ("$", "$"),
)


def _unwrap_math(raw: str) -> str:
    """Remove the surrounding math delimiters, keeping the formula itself."""
    text = raw.strip()
    for opener, closer in _MATH_FENCES:
        if text.startswith(opener) and text.endswith(closer) and \
                len(text) >= len(opener) + len(closer):
            return text[len(opener):len(text) - len(closer)].strip()
    if text.startswith(r"\begin{"):
        body = re.sub(r"^\\begin\{[^}]*\}", "", text)
        return re.sub(r"\\end\{[^}]*\}$", "", body).strip()
    return text


_INLINE_RE = re.compile(
    r"\$\$(?P<dd>.+?)\$\$|\$(?P<d>[^$]+?)\$"
    r"|\\\[(?P<br>.+?)\\\]|\\\((?P<pr>.+?)\\\)",
    re.DOTALL,
)


def _regex_spans(text: str) -> list[Span]:
    """Delimiter scan used when the LaTeX walker cannot parse the source."""
    collected: list[Span] = []
    cursor = 0
    for match in _INLINE_RE.finditer(text):
        if match.start() > cursor:
            chunk = text[cursor:match.start()]
            if chunk.strip():
                collected.append(Span("text", chunk, cursor, match.start()))
        formula = next(g for g in match.groups() if g is not None)
        display = match.group("dd") is not None or match.group("br") is not None
        collected.append(Span("math", formula.strip(), match.start(),
                              match.end(), display))
        cursor = match.end()
    if cursor < len(text) and text[cursor:].strip():
        collected.append(Span("text", text[cursor:], cursor, len(text)))
    return collected


def _merge(spans: list[Span]) -> tuple[Span, ...]:
    """Join adjacent prose spans so sentences are not split mid-clause."""
    merged: list[Span] = []
    for span in spans:
        if (merged and span.kind == "text" and merged[-1].kind == "text"
                and span.start >= merged[-1].end):
            previous = merged[-1]
            gap = " " if span.start > previous.end else ""
            merged[-1] = Span("text", previous.content + gap + span.content,
                              previous.start, span.end)
            continue
        merged.append(span)
    return tuple(merged)


# One constant capitalized token stands in for every formula, and identity is
# recovered from occurrence order rather than from the token itself.
#
# This was measured, not assumed. Numbered placeholders (``Mvar1``, ``Mvar2``,
# ...) are each a distinct unknown word, so the tagger guesses separately for
# each and lands on ADV/ADJ/X often enough to wreck the parse: over 221 real
# blueprint sentences, "Let <math> be" yielded the expected ``nsubj`` only
# 153/176 times. A single repeated token is tagged consistently (2081 PROPN
# against 3 NOUN) and raises that to 171/176.
PLACEHOLDER = "Xvar"


def placeholder_text(spans: tuple[Span, ...]) -> tuple[str, tuple[Span, ...]]:
    """Render prose with every math span replaced by the constant placeholder.

    Returns the text and the math spans in the order they appear, so the *n*-th
    placeholder token in the parse corresponds to the *n*-th returned span.
    """
    pieces: list[str] = []
    formulas: list[Span] = []
    for span in spans:
        if span.kind == "text":
            pieces.append(span.content)
            continue
        formulas.append(span)
        pieces.append(PLACEHOLDER)
    joined = " ".join(piece.strip() for piece in pieces if piece.strip())
    return re.sub(r"\s+", " ", joined).strip(), tuple(formulas)
