"""The canonical symbol table shared by the formal and natural language sides.

Every comparison in this package rests on one premise: a Lean constant, a Unicode
operator, a LaTeX macro and an English phrase that mean the same thing must reduce
to the same canonical symbol. ``LE.le``, ``≤``, ``\\leq`` and "at most" all become
``Le``. Without that, structural comparison is meaningless.

Scope is deliberately narrow, following ``informalization/rules.py``: logical
syntax, ubiquitous relations and arithmetic, and the standard number types.
Domain-specific Mathlib vocabulary does *not* belong here -- it stays an
unresolved ``Const``/``Unknown`` and is handed to the grounding stage. Widening
this table with corpus-specific names would silently turn retrieval failures into
false symbol matches.

Usage:
    from nlfl import vocab
    vocab.from_lean("LE.le")        # -> "Le"
    vocab.from_latex(r"\\leq")       # -> "Le"
    vocab.from_unicode("≤")         # -> "Le"
    vocab.from_phrase("at most")    # -> "Le"
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Symbol:
    """One canonical symbol and every surface form that reduces to it."""

    name: str
    category: str  # quantifier | connective | relation | arith | setop | bigop | constant
    arity: int | None  # None means variadic
    family: str = ""  # coarse class for metric comparison; defaults to ``name``
    lean: tuple[str, ...] = ()  # Lean constant names (as they appear in type_syntax globals)
    glyphs: tuple[str, ...] = ()  # Unicode operators as written in Lean source
    latex: tuple[str, ...] = ()  # LaTeX macros, backslash included
    phrases: tuple[str, ...] = ()  # lemma-normalized English, space separated

    def resolved_family(self) -> str:
        return self.family or self.name


# ---------------------------------------------------------------------------
# Quantifiers and binders
# ---------------------------------------------------------------------------

_QUANTIFIERS = (
    Symbol(
        "Forall", "quantifier", 2,
        lean=("forall",),
        glyphs=("∀",),
        latex=(r"\forall",),
        phrases=("for all", "for every", "for each", "for any", "for arbitrary",
                 "given any", "let", "whenever"),
    ),
    Symbol(
        "Exists", "quantifier", 2,
        lean=("Exists",),
        glyphs=("∃",),
        latex=(r"\exists",),
        phrases=("there exist", "there be", "for some", "one can find",
                 "we can find", "admit"),
    ),
    Symbol(
        "ExistsUnique", "quantifier", 2,
        lean=("ExistsUnique",),
        glyphs=("∃!",),
        latex=(r"\exists!",),
        phrases=("there exist a unique", "there be a unique", "unique",
                 "exactly one", "one and only one"),
    ),
    # `λ` is deliberately absent from the glyph list: in LaTeX prose `\lambda`
    # is overwhelmingly a variable (the convex weights of this very corpus), and
    # the Lean parser recognizes the binder through its own keyword table.
    Symbol("Lambda", "quantifier", 2, lean=("lambda", "fun"), glyphs=("fun", "↦", "=>")),
    Symbol("Let", "quantifier", 3, lean=("let",), phrases=("set", "define", "put", "write")),
)


# ---------------------------------------------------------------------------
# Propositional connectives
#
# ``→`` is genuinely ambiguous in Lean: it is both implication and the function
# type. We canonicalize the glyph to ``Arrow`` and give it the ``Implies``
# family, so metrics can compare at either granularity rather than us guessing.
# ---------------------------------------------------------------------------

_CONNECTIVES = (
    Symbol("And", "connective", 2, lean=("And",), glyphs=("∧",),
           latex=(r"\wedge", r"\land"), phrases=("and", "both", "as well as")),
    Symbol("Or", "connective", 2, lean=("Or",), glyphs=("∨",),
           latex=(r"\vee", r"\lor"), phrases=("or", "either")),
    Symbol("Not", "connective", 1, lean=("Not",), glyphs=("¬",),
           latex=(r"\neg", r"\lnot"), phrases=("not", "no", "fail to")),
    Symbol("Implies", "connective", 2, lean=("Implies",),
           latex=(r"\implies", r"\Rightarrow", r"\longrightarrow"),
           phrases=("imply", "then", "only if", "it follow that", "hence",
                    "therefore", "thus", "so")),
    Symbol("Arrow", "connective", 2, family="Implies", glyphs=("→",),
           latex=(r"\to", r"\rightarrow")),
    Symbol("Iff", "connective", 2, lean=("Iff",), glyphs=("↔",),
           latex=(r"\iff", r"\leftrightarrow", r"\Leftrightarrow"),
           phrases=("if and only if", "iff", "be equivalent to", "precisely when",
                    "exactly when")),
)


# ---------------------------------------------------------------------------
# Relations
# ---------------------------------------------------------------------------

_RELATIONS = (
    Symbol("Eq", "relation", 2, lean=("Eq", "HEq"), glyphs=("=", "≍"),
           phrases=("equal", "be equal to", "coincide with", "agree with")),
    Symbol("Ne", "relation", 2, lean=("Ne",), glyphs=("≠",),
           latex=(r"\ne", r"\neq"), phrases=("differ from", "be different from",
                                             "be distinct from")),
    Symbol("Le", "relation", 2, lean=("LE.le",), glyphs=("≤",),
           latex=(r"\le", r"\leq", r"\leqslant"),
           phrases=("at most", "be at most", "no more than", "not exceed",
                    "be bounded by", "less than or equal to")),
    Symbol("Lt", "relation", 2, lean=("LT.lt",), glyphs=("<",),
           latex=(r"\lt",), phrases=("less than", "be less than", "be smaller than",
                                     "be strictly less than")),
    Symbol("Ge", "relation", 2, lean=("GE.ge",), glyphs=("≥",),
           latex=(r"\ge", r"\geq", r"\geqslant"),
           phrases=("at least", "be at least", "no less than",
                    "greater than or equal to")),
    Symbol("Gt", "relation", 2, lean=("GT.gt",), glyphs=(">",),
           latex=(r"\gt",), phrases=("greater than", "be greater than",
                                     "be larger than", "exceed")),
    # Membership.mem takes the container first in the lean-kg schema; the parsers
    # normalize argument order so Mem is always (element, container).
    Symbol("Mem", "relation", 2, lean=("Membership.mem",), glyphs=("∈",),
           latex=(r"\in",), phrases=("in", "be in", "belong to", "be a member of",
                                     "lie in", "be an element of")),
    Symbol("NotMem", "relation", 2, lean=("Not.mem",), glyphs=("∉",),
           latex=(r"\notin",), phrases=("not in", "not belong to", "outside")),
    Symbol("Subset", "relation", 2, lean=("HasSubset.Subset", "Set.Subset"),
           glyphs=("⊆",), latex=(r"\subseteq", r"\subset"),
           phrases=("be a subset of", "be contained in", "be included in")),
    Symbol("Ssubset", "relation", 2, lean=("HasSSubset.SSubset",), glyphs=("⊂", "⊊"),
           latex=(r"\subsetneq",), phrases=("be a proper subset of",)),
    Symbol("Dvd", "relation", 2, lean=("Dvd.dvd",), glyphs=("∣",),
           latex=(r"\mid",), phrases=("divide", "be a divisor of")),
    Symbol("Equiv", "relation", 2, lean=("Equiv", "HEquiv"), glyphs=("≃", "≅"),
           latex=(r"\simeq", r"\cong"), phrases=("be isomorphic to",
                                                 "be equivalent to")),
    Symbol("Approx", "relation", 2, glyphs=("≈", "∼", "~"),
           latex=(r"\approx", r"\sim"), phrases=("be asymptotic to",
                                                 "be equivalent to")),
)


# ---------------------------------------------------------------------------
# Arithmetic and analytic operators
# ---------------------------------------------------------------------------

_ARITH = (
    Symbol("Add", "arith", 2, lean=("HAdd.hAdd",), glyphs=("+",),
           phrases=("plus", "sum of", "add")),
    Symbol("Sub", "arith", 2, lean=("HSub.hSub",), glyphs=("-",),
           phrases=("minus", "difference of", "subtract")),
    Symbol("Mul", "arith", 2, lean=("HMul.hMul",), glyphs=("*", "·"),
           latex=(r"\cdot", r"\times"), phrases=("time", "product of", "multiply")),
    Symbol("Div", "arith", 2, lean=("HDiv.hDiv",), glyphs=("/",),
           latex=(r"\frac", r"\div"), phrases=("divided by", "quotient of")),
    Symbol("Pow", "arith", 2, lean=("HPow.hPow", "Monoid.npow"), glyphs=("^",),
           phrases=("to the power", "raise to")),
    Symbol("Neg", "arith", 1, lean=("Neg.neg",), phrases=("negative of", "negate")),
    Symbol("Inv", "arith", 1, lean=("Inv.inv",), glyphs=("⁻¹",),
           phrases=("inverse of",)),
    Symbol("Abs", "arith", 1, lean=("abs",),
           latex=(r"\lvert", r"\vert", r"\abs"), phrases=("absolute value of",)),
    Symbol("Norm", "arith", 1, lean=("Norm.norm", "norm"), glyphs=("‖",),
           latex=(r"\lVert", r"\Vert", r"\|", r"\norm"), phrases=("norm of",)),
    Symbol("Comp", "arith", 2, lean=("Function.comp",), glyphs=("∘",),
           latex=(r"\circ",), phrases=("composed with", "composition of")),
    Symbol("Card", "arith", 1,
           lean=("Finset.card", "Nat.card", "Set.ncard", "Cardinal.mk"),
           glyphs=("#",), latex=(r"\#",),
           phrases=("cardinality of", "number of", "size of")),
    # `\vee` and `\wedge` are deliberately left on Or/And: they are ambiguous
    # between logical and lattice readings, and the logical one dominates this
    # corpus. Lattice sup/inf keep only their unambiguous forms.
    Symbol("Sup", "arith", 2, lean=("Sup.sup", "max", "Max.max"), glyphs=("⊔",),
           latex=(r"\sqcup",), phrases=("maximum of", "join of")),
    Symbol("Inf", "arith", 2, lean=("Inf.inf", "min", "Min.min"), glyphs=("⊓",),
           latex=(r"\sqcap",), phrases=("minimum of", "meet of")),
)


# ---------------------------------------------------------------------------
# Set operations and big operators
# ---------------------------------------------------------------------------

_SETOPS = (
    Symbol("Union", "setop", 2, lean=("Union.union",), glyphs=("∪",),
           latex=(r"\cup",), phrases=("union of",)),
    Symbol("Inter", "setop", 2, lean=("Inter.inter",), glyphs=("∩",),
           latex=(r"\cap",), phrases=("intersection of",)),
    Symbol("SDiff", "setop", 2, lean=("SDiff.sdiff",), glyphs=("\\",),
           latex=(r"\setminus",), phrases=("set difference",)),
    Symbol("Compl", "setop", 1, lean=("HasCompl.compl",), glyphs=("ᶜ",),
           phrases=("complement of",)),
    Symbol("SetOf", "setop", 2, lean=("setOf",), phrases=("the set of",)),
    Symbol("Insert", "setop", 2, lean=("Insert.insert",)),
)

_BIGOPS = (
    Symbol("Sum", "bigop", None, lean=("Finset.sum", "tsum", "∑"), glyphs=("∑",),
           latex=(r"\sum",), phrases=("sum", "series", "summation")),
    Symbol("Prod", "bigop", None, lean=("Finset.prod", "tprod"), glyphs=("∏",),
           latex=(r"\prod",), phrases=("product",)),
    Symbol("BigUnion", "bigop", None, lean=("Set.iUnion", "iUnion"), glyphs=("⋃",),
           latex=(r"\bigcup",)),
    Symbol("BigInter", "bigop", None, lean=("Set.iInter", "iInter"), glyphs=("⋂",),
           latex=(r"\bigcap",)),
    Symbol("Integral", "bigop", None,
           lean=("MeasureTheory.integral", "intervalIntegral", "MeasureTheory.lintegral"),
           glyphs=("∫", "∫⁻"), latex=(r"\int",), phrases=("integral of",)),
    Symbol("BigSup", "bigop", None, lean=("iSup", "sSup", "SupSet.sSup"),
           glyphs=("⨆",), latex=(r"\bigsqcup",),
           phrases=("supremum of", "least upper bound")),
    Symbol("BigInf", "bigop", None, lean=("iInf", "sInf", "InfSet.sInf"),
           glyphs=("⨅",), latex=(r"\bigsqcap",),
           phrases=("infimum of", "greatest lower bound")),
    # `∂mu` marks the measure a Lean integral is taken against. Not a classical
    # operator, but it appears in 122 of 949 statements and must not be noise.
    Symbol("WithMeasure", "bigop", 2, glyphs=("∂",),
           phrases=("with respect to",)),
    Symbol("Limit", "bigop", None, lean=("Filter.Tendsto", "Tendsto", "lim"),
           latex=(r"\lim",), phrases=("limit of", "converge to", "converge",
                                      "tend to", "tends to")),
)


# ---------------------------------------------------------------------------
# Standard constants and number types
# ---------------------------------------------------------------------------

_CONSTANTS = (
    Symbol("Nat", "constant", 0, lean=("Nat",), glyphs=("ℕ",),
           latex=(r"\mathbb{N}", r"\N"),
           phrases=("natural number", "positive integer", "nonnegative integer")),
    Symbol("Int", "constant", 0, lean=("Int",), glyphs=("ℤ",),
           latex=(r"\mathbb{Z}", r"\Z"), phrases=("integer",)),
    Symbol("Rat", "constant", 0, lean=("Rat",), glyphs=("ℚ",),
           latex=(r"\mathbb{Q}", r"\Q"), phrases=("rational number", "rational")),
    Symbol("Real", "constant", 0, lean=("Real",), glyphs=("ℝ",),
           latex=(r"\mathbb{R}", r"\R"), phrases=("real number", "real", "reals")),
    Symbol("Complex", "constant", 0, lean=("Complex",), glyphs=("ℂ",),
           latex=(r"\mathbb{C}", r"\C"), phrases=("complex number", "complex")),
    Symbol("NNReal", "constant", 0, lean=("NNReal",), glyphs=("ℝ≥0",),
           phrases=("nonnegative real",)),
    Symbol("ENNReal", "constant", 0, lean=("ENNReal",), glyphs=("ℝ≥0∞",),
           phrases=("extended nonnegative real",)),
    Symbol("Prop", "constant", 0, lean=("Prop",),
           phrases=("proposition", "statement")),
    Symbol("Type", "constant", 0, lean=("Type", "Sort"),
           phrases=("type", "set", "space")),
    Symbol("Set", "constant", 1, lean=("Set",), phrases=("set", "subset", "family")),
    Symbol("ProdType", "constant", 2, lean=("Prod",), glyphs=("×",),
           phrases=("product of", "pair of", "cartesian product")),
    Symbol("Subtype", "constant", 2, lean=("Subtype",), glyphs=("//",),
           phrases=("subtype",)),
    Symbol("Top", "constant", 0, lean=("True", "Top.top"), glyphs=("⊤",),
           latex=(r"\top",), phrases=("true",)),
    Symbol("Bot", "constant", 0, lean=("False", "Bot.bot"), glyphs=("⊥",),
           latex=(r"\bot",), phrases=("false",)),
    Symbol("EmptySet", "constant", 0, lean=("EmptyCollection.emptyCollection",),
           glyphs=("∅",), latex=(r"\emptyset", r"\varnothing"),
           phrases=("empty set", "empty")),
    Symbol("Univ", "constant", 0, lean=("Set.univ",),
           phrases=("whole space", "everything")),
    # `Top.top` is deliberately left to Top: in Lean `∞` is that lattice top
    # specialized to ENNReal, and conflating the two would make every lattice
    # statement look like an assertion about infinity.
    Symbol("Infinity", "constant", 0, glyphs=("∞",),
           latex=(r"\infty",), phrases=("infinity", "infinite")),
    # `↦` stays with Lambda, where it is Lean's function-abstraction arrow. In
    # LaTeX prose `\mapsto` describes a map rather than abstracting a variable.
    Symbol("Mapsto", "constant", 0, latex=(r"\mapsto",), phrases=("maps to",)),
    Symbol("Zero", "constant", 0, lean=("Zero.zero", "OfNat.ofNat"), phrases=("zero",)),
    Symbol("One", "constant", 0, lean=("One.one",), phrases=("one", "unity")),
)


SYMBOLS: tuple[Symbol, ...] = (
    _QUANTIFIERS + _CONNECTIVES + _RELATIONS + _ARITH + _SETOPS + _BIGOPS + _CONSTANTS
)


# ---------------------------------------------------------------------------
# Derived lookup indices
#
# Built once at import. Collisions are a bug in the table above rather than
# something to resolve at runtime, so we raise instead of picking a winner --
# a silent collision would make two different symbols compare as equal.
# ---------------------------------------------------------------------------


def _index(attr: str) -> dict[str, str]:
    table: dict[str, str] = {}
    for symbol in SYMBOLS:
        for form in getattr(symbol, attr):
            existing = table.get(form)
            if existing is not None and existing != symbol.name:
                raise ValueError(
                    f"vocab collision on {attr} form {form!r}: "
                    f"{existing} vs {symbol.name}"
                )
            table[form] = symbol.name
    return table


BY_NAME: dict[str, Symbol] = {}
for _symbol in SYMBOLS:
    if _symbol.name in BY_NAME:
        raise ValueError(f"duplicate canonical symbol {_symbol.name!r}")
    BY_NAME[_symbol.name] = _symbol

LEAN_INDEX = _index("lean")
GLYPH_INDEX = _index("glyphs")
LATEX_INDEX = _index("latex")

# Phrases are the one index where collisions are expected and benign: "be
# equivalent to" is legitimately both Iff and Equiv, "set" is both Let and Set.
# The NL side needs all candidates and disambiguates by syntactic context, so
# this index maps to a tuple rather than raising.
PHRASE_INDEX: dict[str, tuple[str, ...]] = {}
for _symbol in SYMBOLS:
    for _phrase in _symbol.phrases:
        PHRASE_INDEX[_phrase] = PHRASE_INDEX.get(_phrase, ()) + (_symbol.name,)

# Longest phrase in tokens, so the NL matcher knows its n-gram window.
MAX_PHRASE_TOKENS = max((len(p.split()) for p in PHRASE_INDEX), default=1)

QUANTIFIER_NAMES = frozenset(s.name for s in SYMBOLS if s.category == "quantifier")
CONNECTIVE_NAMES = frozenset(s.name for s in SYMBOLS if s.category == "connective")
RELATION_NAMES = frozenset(s.name for s in SYMBOLS if s.category == "relation")

# The glyphs used when rendering a skeleton, so a skeleton string stays readable
# in reports and golden tests.
SKELETON_GLYPHS = {
    "Forall": "∀", "Exists": "∃", "ExistsUnique": "∃!", "Lambda": "λ", "Let": "≔",
    "And": "∧", "Or": "∨", "Not": "¬", "Implies": "→", "Arrow": "→", "Iff": "↔",
}


# ---------------------------------------------------------------------------
# Public lookups
# ---------------------------------------------------------------------------


def from_lean(name: str) -> str | None:
    """Canonical symbol for a Lean constant name, or None if domain-specific.

    Tries the fully qualified name, then successively shorter dotted suffixes,
    longest first. Canonical Lean names are often two components (``LE.le``,
    ``Membership.mem``), so matching only the final component would miss them,
    while trying longest-first keeps the most specific entry winning.
    """
    if name in LEAN_INDEX:
        return LEAN_INDEX[name]
    parts = name.split(".")
    for start in range(1, len(parts)):
        candidate = ".".join(parts[start:])
        if candidate in LEAN_INDEX:
            return LEAN_INDEX[candidate]
    return None


def from_glyph(text: str) -> str | None:
    """Canonical symbol for a Unicode operator as written in Lean source."""
    return GLYPH_INDEX.get(text)


def from_latex(macro: str) -> str | None:
    """Canonical symbol for a LaTeX macro or glyph.

    Accepts both ``\\leq`` and ``leq``, and falls back to the glyph index so
    literal ``=``/``<`` inside math mode resolve too.
    """
    if macro in LATEX_INDEX:
        return LATEX_INDEX[macro]
    if not macro.startswith("\\") and "\\" + macro in LATEX_INDEX:
        return LATEX_INDEX["\\" + macro]
    return GLYPH_INDEX.get(macro)


def from_phrase(phrase: str) -> tuple[str, ...]:
    """Candidate canonical symbols for a lemma-normalized English phrase."""
    return PHRASE_INDEX.get(phrase.lower(), ())


def family(name: str) -> str:
    """Coarse class of a canonical symbol, for granularity-tolerant matching."""
    symbol = BY_NAME.get(name)
    return symbol.resolved_family() if symbol else name


def is_logical(name: str) -> bool:
    """True for quantifiers and connectives -- the skeleton-bearing symbols."""
    return name in QUANTIFIER_NAMES or name in CONNECTIVE_NAMES
