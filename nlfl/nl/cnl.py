"""Project an English dependency parse onto the shared IR.

Mathematical English in blueprints is highly stereotyped, which is what makes a
controlled-language treatment viable: "Let $E$ be a Hilbert space", "then there
exists $x$ such that ...", "for all $k \\in \\mathbb{N}$". Each such construction
is recognized from **dependency arcs and lemmas**, not from surface strings, so
"for every", "for each" and "for any" are one rule rather than three.

Rule priorities follow measured frequency over the 949-pair corpus:

===========================  =====  ==============================
construction                 pairs  IR
===========================  =====  ==============================
``Let X be a/an NP``           286  ``Forall(X, TypeClass(NP))``
``for all/every/each X``       322  ``Forall(X, ...)``
``if P then Q``                120  ``Implies(P, Q)``
``there exists X (s.t. P)``     72  ``Exists(X, P)``
``P if and only if Q``          17  ``Iff(P, Q)``
``unique``                       4  ``ExistsUnique``
===========================  =====  ==============================

Anything unmatched becomes an ``Unknown`` node carrying its text, and the
proportion is reported. A rule that silently dropped a clause would inflate
apparent agreement between the two languages, so coverage is a first-class
output rather than a diagnostic.

Usage:
    from nlfl.nl import cnl
    result = cnl.from_content(properties["content"])
    result.tree
    result.stats["unmatched_clauses"]
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .. import ir
from ..ir import Node
from . import depparse, mathlex, segment

# Lemmas that introduce a universally quantified variable.
_UNIVERSAL_DETERMINERS = frozenset({"all", "every", "each", "any", "arbitrary"})

# Lemmas that mark the body of a quantifier or a hypothesis.
_SUCH_THAT = ("such", "that")

# Copular predicates that assert a property rather than introduce a variable.
_COPULAS = frozenset({"be"})

# Parts of speech that carry mathematical vocabulary rather than sentence glue.
_CONTENT_POS = frozenset({"NOUN", "PROPN", "ADJ", "VERB"})

# Words that are grammar or discourse rather than mathematics. Everything else is
# kept: over-filtering here would discard the domain terms this exists to capture.
_NON_TERMS = frozenset({
    "be", "have", "do", "let", "suppose", "assume", "consider", "denote",
    "following", "give", "such", "then", "thus", "hence", "therefore", "also",
    "note", "recall", "see", "use", "get", "take", "want", "need", "call",
    "say", "write", "show", "prove", "obtain", "apply", "case", "lemma",
    "theorem", "proposition", "corollary", "proof", "definition", "remark",
    "statement", "result", "above", "below", "next", "first", "second", "last",
})

# Verbs that state a conclusion about an already-introduced object. Kept small
# and explicit: each becomes a predicate whose name goes to grounding.
_PREDICATE_VERBS = frozenset({
    "converge", "exist", "hold", "satisfy", "tend", "vanish", "diverge",
    "coincide", "commute", "extend", "imply", "follow",
})


@dataclass(frozen=True)
class Clause:
    """One recognized CNL construction and the IR fragment it produced."""

    kind: str  # binder | constraint | relation | implies | iff | predicate | unknown
    node: Node
    rule: str
    text: str


@dataclass
class CnlParse:
    """The natural-language statement as one comparable tree."""

    tree: Node
    clauses: tuple[Clause, ...]
    stats: dict[str, int] = field(default_factory=dict)

    def skeleton(self) -> str:
        return ir.skeleton(self.tree)


class _Resolver:
    """Maps placeholder tokens back to the formulas they replaced.

    Every formula becomes the same token, so identity comes from occurrence
    order: the *n*-th placeholder in the document is the *n*-th math span.
    """

    def __init__(self, doc, formulas: tuple[segment.Span, ...]) -> None:
        self.formulas = formulas
        self.index: dict[int, int] = {}
        seen = 0
        for token in doc:
            if token.text == segment.PLACEHOLDER:
                self.index[token.i] = seen
                seen += 1
        self.used: set[int] = set()
        self.unknown_tokens = 0

    def is_placeholder(self, token) -> bool:
        return token.i in self.index

    def span(self, token) -> segment.Span | None:
        position = self.index.get(token.i)
        if position is None or position >= len(self.formulas):
            return None
        return self.formulas[position]

    def node(self, token) -> Node:
        """IR for the formula a placeholder stands for."""
        position = self.index.get(token.i)
        span = self.span(token)
        if span is None:
            return Node("Unknown", "", (), src="nl:text")
        self.used.add(position)
        tree, stats = mathlex.parse_with_stats(
            span.content, src="nl:math", offset=span.start)
        self.unknown_tokens += stats.get("unknown", 0)
        return tree

    def name(self, token) -> str:
        """The variable name a placeholder denotes, when it is a bare variable.

        Only a lone variable yields a binder name; `$x_n^{(i)}$` is a compound
        expression, not something a quantifier can bind.
        """
        node = self.node(token)
        return node.label if node.kind == "Var" else ""

    def unused(self) -> tuple[segment.Span, ...]:
        return tuple(span for position, span in enumerate(self.formulas)
                     if position not in self.used)


def _typeclass_from_phrase(text: str, anchor: str) -> Node:
    """A predicate noun phrase becomes a constraint awaiting grounding.

    "Hilbert space" is not in the canonical vocabulary and must not be forced
    into it; it stays an ``Unknown`` inside a ``TypeClass`` so the grounding stage
    can try to match it against a Mathlib name, and so a failure to match is
    visible.
    """
    return Node("TypeClass", "", (Node("Unknown", text, (), src="nl:text",
                                       anchor=anchor),), src="nl:text",
                anchor=anchor)


def _extract(sentence, resolver: _Resolver, stats: dict[str, int]) -> list[Clause]:
    """Recognize every CNL construction in one sentence."""
    clauses: list[Clause] = []
    consumed: set[int] = set()

    def claim(token) -> None:
        for item in token.subtree:
            consumed.add(item.i)

    for token in sentence:
        # ---- "Let X be a Hilbert space" / "X is bounded" -------------------
        if token.lemma_ in _COPULAS:
            subjects = [c for c in token.children if c.dep_ in {"nsubj", "nsubjpass"}]
            predicates = [c for c in token.children
                          if c.dep_ in {"attr", "acomp", "oprd"}]
            if subjects and predicates:
                subject, predicate = subjects[0], predicates[0]
                phrase = depparse.head_phrase(predicate)
                anchor = f"{predicate.idx}:{predicate.idx + len(predicate.text)}"
                introduced = _is_introduction(token)
                if resolver.is_placeholder(subject):
                    name = resolver.name(subject)
                    if introduced and name:
                        clauses.append(Clause(
                            "binder",
                            Node("Forall", name,
                                 (_typeclass_from_phrase(phrase, anchor),
                                  Node("Hole", "", (), src="nl:text")),
                                 src="nl:text", anchor=anchor),
                            "let-x-be-np", sentence.text))
                    else:
                        constraint = Node(
                            "TypeClass", "",
                            (Node("Unknown", phrase, (), src="nl:text", anchor=anchor),
                             Node("Var", name or "", (), src="nl:text")),
                            src="nl:text", anchor=anchor)
                        clauses.append(Clause("constraint", constraint,
                                              "x-is-adj", sentence.text))
                    claim(token)
                    continue

        # ---- "for all / every / each X" ------------------------------------
        if token.lemma_ in _UNIVERSAL_DETERMINERS and token.dep_ in {"det", "amod",
                                                                    "advmod"}:
            target = _quantified_target(token, resolver)
            if target is not None:
                name = resolver.name(target)
                clauses.append(Clause(
                    "binder",
                    Node("Forall", name,
                         (resolver.node(target) if not name else
                          Node("Hole", "", (), src="nl:text"),
                          Node("Hole", "", (), src="nl:text")),
                         src="nl:text"),
                    "for-all-x", sentence.text))
                consumed.add(token.i)
                consumed.add(target.i)
                continue

        # ---- "there exists X" ----------------------------------------------
        if token.lemma_ == "exist" and any(c.dep_ == "expl" for c in token.children):
            objects = [c for c in token.children
                       if c.dep_ in {"dobj", "attr", "nsubj", "obj"}]
            existent = objects[0] if objects else None
            name = resolver.name(existent) if (
                existent is not None and resolver.is_placeholder(existent)) else ""
            label = name or (depparse.head_phrase(existent) if existent is not None else "")
            body = Node("Hole", "", (), src="nl:text")
            if existent is not None and not name:
                body = Node("Unknown", label, (), src="nl:text")
            clauses.append(Clause(
                "binder",
                Node("Exists", name, (Node("Hole", "", (), src="nl:text"), body),
                     src="nl:text"),
                "there-exists-x", sentence.text))
            consumed.add(token.i)
            if existent is not None:
                consumed.add(existent.i)
            continue

        # ---- "if P then Q" and "if and only if" ----------------------------
        if token.lemma_ == "if" and token.dep_ == "mark":
            biconditional = _is_biconditional(token)
            head = token.head
            antecedent = _fragment(head, resolver, exclude={token.i})
            clauses.append(Clause(
                "iff" if biconditional else "implies",
                Node("Iff" if biconditional else "Implies", "",
                     (antecedent, Node("Hole", "", (), src="nl:text")),
                     src="nl:text"),
                "iff" if biconditional else "if-then", sentence.text))
            consumed.add(token.i)
            continue

        # ---- "unique" ------------------------------------------------------
        if token.lemma_ == "unique":
            clauses.append(Clause(
                "binder",
                Node("ExistsUnique", "",
                     (Node("Hole", "", (), src="nl:text"),
                      Node("Hole", "", (), src="nl:text")), src="nl:text"),
                "unique", sentence.text))
            consumed.add(token.i)
            continue

        # ---- conclusion verbs ("converges", "holds", "tends to") ----------
        if token.pos_ in {"VERB"} and token.lemma_ in _PREDICATE_VERBS:
            subjects = [c for c in token.children if c.dep_ in {"nsubj", "nsubjpass"}]
            argument = subjects[0] if subjects else None
            children = ()
            if argument is not None and resolver.is_placeholder(argument):
                children = (resolver.node(argument),)
            clauses.append(Clause(
                "predicate",
                Node("Unknown", token.lemma_, children, src="nl:text"),
                "predicate-verb", sentence.text))
            consumed.add(token.i)
            continue

    # ---- formulas that no rule consumed --------------------------------
    for token in sentence:
        if resolver.is_placeholder(token) and token.i not in consumed:
            node = resolver.node(token)
            # A bare variable on its own carries no assertion; only relational
            # formulas are worth recording as clauses.
            if node.kind in {"Rel"} or node.kind in ir.CONNECTIVE_KINDS:
                clauses.append(Clause("relation", node, "bare-formula",
                                      sentence.text))
            elif node.kind != "Var":
                clauses.append(Clause("relation", node, "bare-formula",
                                      sentence.text))

    if not clauses:
        stats["unmatched_sentences"] = stats.get("unmatched_sentences", 0) + 1
        clauses.append(Clause("unknown",
                              Node("Unknown", sentence.text.strip()[:80], (),
                                   src="nl:text"),
                              "none", sentence.text))

    # The sentence's remaining content words. Without these the tree keeps only
    # the *logical* skeleton and discards the mathematical vocabulary -- and it is
    # that vocabulary the formal side spells out as constant names
    # (`CompleteSpace`, `InnerProductSpace`, `komlosFormula`). Measured against
    # hard negatives, dropping it made the tree comparison weaker than plain
    # subword overlap, so the terms belong in the tree where they are visible and
    # groundable rather than in a side channel.
    terms = tuple(
        Node("Unknown", token.lemma_.lower(), (), src="nl:text",
             anchor=f"{token.idx}:{token.idx + len(token.text)}",
             attrs=(("role", "term"),))
        for token in sentence
        if token.pos_ in _CONTENT_POS
        and token.lemma_.lower() not in _NON_TERMS
        and not resolver.is_placeholder(token)
        and len(token.lemma_) > 2
    )
    if terms:
        clauses.append(Clause("terms", Node("Group", "terms", terms, src="nl:text"),
                              "content-terms", sentence.text))
    return clauses


def _is_introduction(copula) -> bool:
    """True when the copula sits under an imperative "let"/"suppose"/"consider".

    That is what separates *introducing* a variable ("Let $E$ be a Hilbert
    space", a binder) from *asserting* a property of one already introduced
    ("$f$ is measurable", a constraint).
    """
    node = copula
    for _ in range(4):
        if node.lemma_ in {"let", "suppose", "assume", "consider", "define"}:
            return True
        for child in node.children:
            if child.lemma_ in {"let", "suppose", "assume", "consider"} and \
                    child.dep_ in {"advmod", "advcl", "aux", "mark"}:
                return True
        if node.head is node:
            break
        node = node.head
    return False


def _is_biconditional(mark) -> bool:
    """Detect "if and only if" from the tokens following the ``if`` marker."""
    document = mark.doc
    window = [t.lower_ for t in document[mark.i:mark.i + 4]]
    return "only" in window and "if" in window[1:]


def _quantified_target(determiner, resolver: _Resolver):
    """The token a universal determiner quantifies over.

    Prefers a placeholder (the quantified variable is virtually always a
    formula), then falls back to the determiner's head noun.
    """
    head = determiner.head
    if resolver.is_placeholder(head):
        return head
    for sibling in head.children:
        if resolver.is_placeholder(sibling):
            return sibling
    for following in determiner.doc[determiner.i + 1:determiner.i + 4]:
        if resolver.is_placeholder(following):
            return following
    return head if head.pos_ in {"NOUN", "PROPN"} else None


def _fragment(token, resolver: _Resolver, *, exclude: set[int]) -> Node:
    """IR for an arbitrary clause: its formulas conjoined, else its text."""
    pieces = [resolver.node(item) for item in token.subtree
              if resolver.is_placeholder(item) and item.i not in exclude]
    if not pieces:
        return Node("Unknown", depparse.phrase(token)[:80], (), src="nl:text")
    if len(pieces) == 1:
        return pieces[0]
    return Node("And", "", tuple(pieces), src="nl:text")


def compose(clauses: tuple[Clause, ...]) -> Node:
    """Nest the clauses into one tree, hypotheses outermost.

    This mirrors the shape the Lean side produces -- a binder telescope wrapped
    around a conclusion -- which is precisely what makes the two trees
    comparable. Binders and implications become the spine, in the order the
    author wrote them; constraints, relations and predicates become the body.
    """
    spine = [c for c in clauses if c.kind in {"binder", "implies", "iff"}]
    body_clauses = [c for c in clauses
                    if c.kind in {"constraint", "relation", "predicate", "unknown",
                                  "terms"}]

    if body_clauses:
        body = body_clauses[0].node
        for clause in body_clauses[1:]:
            body = Node("And", "", (body, clause.node), src="nl:text")
    else:
        body = Node("Hole", "", (), src="nl:text")

    for clause in reversed(spine):
        node = clause.node
        children = list(node.children)
        # Each spine node was built with a placeholder body; fill it in so the
        # nesting order reflects the order the constructions were written.
        if children:
            children[-1] = body
        else:
            children = [body]
        body = Node(node.kind, node.label, tuple(children), src=node.src,
                    anchor=node.anchor)
    return body


def from_content(content: str, *, model: str = depparse.DEFAULT_MODEL) -> CnlParse:
    """Parse a LaTeX blueprint statement into the shared IR."""
    spans = segment.segment(content)
    text, formulas = segment.placeholder_text(spans)
    stats: dict[str, int] = {
        "math_spans": len(formulas),
        "text_chars": sum(len(s.content) for s in spans if s.kind == "text"),
    }
    if not text:
        return CnlParse(Node("Hole", "", (), src="nl:text"), (), stats)

    document = depparse.parse(text, model=model)
    resolver = _Resolver(document, formulas)

    clauses: list[Clause] = []
    sentences = list(document.sents)
    stats["sentences"] = len(sentences)
    for sentence in sentences:
        clauses.extend(_extract(sentence, resolver, stats))

    tree = compose(tuple(clauses))

    stats["clauses"] = len(clauses)
    stats["unmatched_clauses"] = sum(1 for c in clauses if c.kind == "unknown")
    stats["math_spans_used"] = len(resolver.used)
    stats["math_spans_unused"] = len(resolver.unused())
    stats["math_unknown_tokens"] = resolver.unknown_tokens
    stats["tree_size"] = tree.size()
    for clause in clauses:
        key = f"rule_{clause.rule}"
        stats[key] = stats.get(key, 0) + 1
    return CnlParse(tree, tuple(clauses), stats)
