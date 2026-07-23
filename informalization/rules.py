"""Small foundational rule set plus generic identifier normalization."""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

from .latex import GREEK, SUBSCRIPTS, SUPERSCRIPTS


@dataclass(frozen=True)
class OperatorRule:
    arity: int
    text: str
    kind: str = "infix"
    precedence: int = 40
    reverse_operands: bool = False


# These constants are logical syntax, ubiquitous relations/arithmetic, or
# elaborator encodings of literals. Domain-specific Mathlib names do not
# belong here: the structural fallback preserves them as identifiers.
CORE_OPERATORS = {
    "Eq": OperatorRule(2, "="),
    "HEq": OperatorRule(2, r"\overset{\mathrm{HEq}}{=}"),
    "Iff": OperatorRule(2, "if and only if", "phrase", 10),
    "And": OperatorRule(2, "and", "phrase", 30),
    "Or": OperatorRule(2, "or", "phrase", 20),
    "Not": OperatorRule(1, "not", "prefix", 80),
    "LT.lt": OperatorRule(2, "<"),
    "LE.le": OperatorRule(2, r"\le"),
    "GT.gt": OperatorRule(2, ">"),
    "GE.ge": OperatorRule(2, r"\ge"),
    "HAdd.hAdd": OperatorRule(2, "+", "infix", 50),
    "HSub.hSub": OperatorRule(2, "-", "infix", 50),
    "HMul.hMul": OperatorRule(2, r"\cdot", "infix", 60),
    "HDiv.hDiv": OperatorRule(2, "/", "infix", 60),
    "HPow.hPow": OperatorRule(2, "^", "infix", 70),
    "Neg.neg": OperatorRule(1, "-", "prefix", 80),
    "Inv.inv": OperatorRule(1, r"^{-1}", "postfix", 80),
    # Kernel Membership.mem receives container then element in this schema.
    "Membership.mem": OperatorRule(2, r"\in", "infix", 40, True),
    "Ne": OperatorRule(2, r"\ne"),
    "Dvd.dvd": OperatorRule(2, r"\mid"),
    "HasSubset.Subset": OperatorRule(2, r"\subseteq"),
    "Set.Subset": OperatorRule(2, r"\subseteq"),
    "Union.union": OperatorRule(2, r"\cup", "infix", 50),
    "Inter.inter": OperatorRule(2, r"\cap", "infix", 60),
    "SDiff.sdiff": OperatorRule(2, r"\setminus", "infix", 50),
}


_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_DIGIT_BOUNDARY = re.compile(r"(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])")


def short_identifier(name: str) -> str:
    """Keep the meaningful final component without inventing terminology."""
    part = name.rsplit(".", 1)[-1]
    return part or name


def normalize_identifier(name: str) -> str:
    """Generic search/tokenization form derived only from identifier shape."""
    segments: list[str] = []
    for dotted in name.split("."):
        if not dotted or dotted.startswith("_hyg") or dotted.startswith("_@"):
            continue
        expanded: list[str] = []
        for char in dotted:
            if char in GREEK:
                expanded.append(" " + GREEK[char].lstrip("\\") + " ")
                continue
            unicode_name = unicodedata.name(char, "")
            if unicode_name.startswith("MATHEMATICAL "):
                base = unicodedata.normalize("NFKD", char)
                styles = [style for style in ("DOUBLE-STRUCK", "FRAKTUR", "SCRIPT", "BOLD", "ITALIC", "SANS-SERIF", "MONOSPACE") if style in unicode_name]
                expanded.append(" " + " ".join(styles).lower() + " " + base + " ")
                continue
            expanded.append(char)
        clean = "".join(expanded).translate(SUBSCRIPTS).translate(SUPERSCRIPTS)
        clean = clean.replace("_", " ").replace("'", " prime ")
        clean = _CAMEL_BOUNDARY.sub(" ", clean)
        clean = _DIGIT_BOUNDARY.sub(" ", clean)
        segments.extend(clean.split())
    return " ".join(piece.casefold() for piece in segments)


def display_binder_name(name: str, depth: int) -> str:
    if "._@" in name:
        name = name.split("._@", 1)[0]
    if not name or name == "_" or name.startswith("inst._@"):
        return f"x{depth}"
    return name
