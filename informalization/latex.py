"""General Unicode/identifier to TeX normalization.

The rules are based on Unicode character classes and mathematical alphabets,
not on names collected from a particular Lean corpus.
"""

from __future__ import annotations

import re
import unicodedata


GREEK = {
    "Α": r"\Alpha", "Β": r"\Beta", "Γ": r"\Gamma", "Δ": r"\Delta",
    "Ε": r"\Epsilon", "Ζ": r"\Zeta", "Η": r"\Eta", "Θ": r"\Theta",
    "Ι": r"\Iota", "Κ": r"\Kappa", "Λ": r"\Lambda", "Μ": r"\Mu",
    "Ν": r"\Nu", "Ξ": r"\Xi", "Ο": "O", "Π": r"\Pi", "Ρ": r"\Rho",
    "Σ": r"\Sigma", "Τ": r"\Tau", "Υ": r"\Upsilon", "Φ": r"\Phi",
    "Χ": r"\Chi", "Ψ": r"\Psi", "Ω": r"\Omega",
    "α": r"\alpha", "β": r"\beta", "γ": r"\gamma", "δ": r"\delta",
    "ε": r"\varepsilon", "ϵ": r"\epsilon", "ζ": r"\zeta", "η": r"\eta",
    "θ": r"\theta", "ϑ": r"\vartheta", "ι": r"\iota", "κ": r"\kappa",
    "ϰ": r"\varkappa", "λ": r"\lambda", "μ": r"\mu", "ν": r"\nu",
    "ξ": r"\xi", "ο": "o", "π": r"\pi", "ϖ": r"\varpi", "ρ": r"\rho",
    "ϱ": r"\varrho", "σ": r"\sigma", "ς": r"\varsigma", "τ": r"\tau",
    "υ": r"\upsilon", "φ": r"\varphi", "ϕ": r"\phi", "χ": r"\chi",
    "ψ": r"\psi", "ω": r"\omega",
}

SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎", "0123456789+-=()")
SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾", "0123456789+-=()")
_SUB_CHARS = set("₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
_SUPER_CHARS = set("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾")
_TEX_SPECIAL = {"#": r"\#", "$": r"\$", "%": r"\%", "&": r"\&", "{": r"\{", "}": r"\}"}

STANDARD_CONSTANTS = {
    "Nat": r"\mathbb{N}", "Int": r"\mathbb{Z}", "Rat": r"\mathbb{Q}",
    "Real": r"\mathbb{R}", "Complex": r"\mathbb{C}", "Bool": r"\mathbb{B}",
    "NNReal": r"\mathbb{R}_{\ge 0}", "ENNReal": r"\overline{\mathbb{R}}_{\ge 0}",
    "True": r"\top", "False": r"\bot", "Prop": r"\mathsf{Prop}",
}


def _styled_character(char: str) -> str | None:
    name = unicodedata.name(char, "")
    if not name.startswith("MATHEMATICAL "):
        return None
    base = unicodedata.normalize("NFKD", char)
    if not base or base == char:
        return None
    rendered = GREEK.get(base, base)
    if "DOUBLE-STRUCK" in name:
        command = "mathbb"
    elif "FRAKTUR" in name:
        command = "mathfrak"
    elif "SCRIPT" in name:
        command = "mathcal"
    elif "SANS-SERIF" in name:
        command = "mathsf"
    elif "MONOSPACE" in name:
        command = "mathtt"
    elif "BOLD" in name:
        command = "mathbf"
    elif "ITALIC" in name:
        command = "mathit"
    else:
        return rendered
    return rf"\{command}{{{rendered}}}"


def tex_identifier(identifier: str) -> str:
    """Convert a Lean identifier into TeX without interpreting its meaning."""
    pieces: list[str] = []
    i = 0
    while i < len(identifier):
        char = identifier[i]
        if char in _SUB_CHARS:
            j = i + 1
            while j < len(identifier) and identifier[j] in _SUB_CHARS:
                j += 1
            pieces.append("_{" + identifier[i:j].translate(SUBSCRIPTS) + "}")
            i = j
            continue
        if char in _SUPER_CHARS:
            j = i + 1
            while j < len(identifier) and identifier[j] in _SUPER_CHARS:
                j += 1
            pieces.append("^{" + identifier[i:j].translate(SUPERSCRIPTS) + "}")
            i = j
            continue
        if char in {"'", "′"}:
            pieces.append(r"^{\prime}")
        elif char == "_":
            # Lean underscores are name separators, not mathematical subscripts.
            pieces.append(r"\_")
        else:
            pieces.append(GREEK.get(char) or _styled_character(char) or _TEX_SPECIAL.get(char, char))
        i += 1
    return "".join(pieces)


def tex_constant(name: str, *, applied: bool = False) -> str:
    short = name.rsplit(".", 1)[-1]
    if short in STANDARD_CONSTANTS:
        return STANDARD_CONSTANTS[short]
    return tex_identifier(short)


def tex_string(value: str) -> str:
    escaped = re.sub(r"([\\{}])", r"\\\1", value)
    return rf"\texttt{{{escaped}}}"
