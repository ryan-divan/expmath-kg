"""Dependency parse of the placeholder-substituted prose.

The representation produced here is the one the Google Cloud Natural Language
API documents: a tree with exactly one head per token, a labelled arc to that
head, and per-token morphology. spaCy supplies the same thing offline and
deterministically -- ``token.head`` / ``token.dep_`` for the arc, ``pos_`` /
``tag_`` / ``morph`` for the morphology, plus ``lemma_``.

That is a *syntactic* tree over words, not a semantic graph over mathematical
objects. Turning it into the latter is the job of :mod:`nlfl.nl.cnl`, which
projects these arcs onto the shared IR; the dependency graph over entities then
comes from :func:`nlfl.ir.dependency_graph`.

The model is loaded once and cached, since loading dominates the cost of parsing
a thousand short statements.

Usage:
    from nlfl.nl import depparse
    doc = depparse.parse("Let Xvar be a Hilbert space .")
    depparse.to_records(doc)   # analyzeSyntax-shaped dicts
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

DEFAULT_MODEL = "en_core_web_sm"

# Loading the parser is the expensive step, and the tagger/parser weights are
# fixed, so parses are reproducible across runs for a given model version.
_DISABLED = ("ner",)


class ModelUnavailable(RuntimeError):
    """Raised when the requested spaCy model is not installed."""


@lru_cache(maxsize=4)
def load(model: str = DEFAULT_MODEL):
    """Load and cache a spaCy pipeline, with the entity recognizer disabled."""
    try:
        import spacy
    except ImportError as error:  # pragma: no cover - environment dependent
        raise ModelUnavailable("spacy is not installed") from error
    try:
        return spacy.load(model, disable=list(_DISABLED))
    except OSError as error:
        raise ModelUnavailable(
            f"spaCy model {model!r} is not installed; "
            f"run: python -m spacy download {model}"
        ) from error


def parse(text: str, *, model: str = DEFAULT_MODEL):
    """Dependency-parse prose that has already had its math substituted out."""
    return load(model)(text)


def to_records(doc) -> list[dict[str, Any]]:
    """Serialize a parse in the shape the Cloud NL API returns.

    Useful for inspection and for golden tests: it pins the exact arcs and
    morphology a rule fired on, so a model upgrade that changes a parse shows up
    as a diff rather than as a silent change in metric values.
    """
    return [
        {
            "text": token.text,
            "lemma": token.lemma_,
            "partOfSpeech": {
                "tag": token.pos_,
                "fineTag": token.tag_,
                **{key: value[0] for key, value in token.morph.to_dict().items()
                   if isinstance(value, str) or value},
            },
            "dependencyEdge": {
                "headTokenIndex": token.head.i,
                "label": token.dep_.upper(),
            },
        }
        for token in doc
    ]


def phrase(token, *, skip_determiners: bool = True) -> str:
    """Lemma-joined text of a token's subtree, read as a noun phrase.

    Determiners and punctuation are dropped so that "a Hilbert space" and "the
    Hilbert space" produce the same key, which is what the grounding stage needs
    to look the phrase up.
    """
    parts = []
    for item in token.subtree:
        if item.is_punct:
            continue
        if skip_determiners and item.dep_ == "det":
            continue
        parts.append(item.lemma_.lower())
    return " ".join(parts).strip()


def head_phrase(token) -> str:
    """The token's own lemma plus its adjectival and compound modifiers.

    Narrower than :func:`phrase`: it stops before prepositional attachments, so
    "bounded sequence in Mvar" yields "bounded sequence" rather than dragging the
    whole postmodifier along.
    """
    modifiers = [
        child.lemma_.lower() for child in token.lefts
        if child.dep_ in {"amod", "compound", "nmod", "nummod"}
    ]
    return " ".join([*modifiers, token.lemma_.lower()]).strip()
