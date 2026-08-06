r"""A structural prior on the score matrix: does the *kind* even match?

A blueprint `\begin{definition}` is formalised by a Lean `def`, and a
`\begin{lemma}` by a `theorem`. The embedding does not know this. It reads two
pieces of text and reports a cosine; that a `def` cannot be the formalisation of
a lemma is a fact about Lean, not about the prose.

Encoding it is free, needs no model, and is completely independent of the
retriever -- which is the property that everything else in this package lacked.
Measured on true edges against the top-20 candidates they were drawn from:

    project            agreement on true edges    on candidates
    pfr                              0.980            0.891
    brownian-motion                  0.920            0.789
    ergodic-theory                   0.930            0.787
    carleson                         0.979            0.941

So kind agreement is 4-14 points more common among correct pairs than among
plausible ones. Not decisive alone; useful as a tilt.

## Why a tilt and not a filter

The agreement is 0.92-0.98, not 1.00. Blueprints really do formalise a
"definition" as a theorem sometimes (an inductive predicate, a characterisation
lemma standing in for a definition), and `ergodic-theory` has 16 true
`theorem -> def` edges. A hard filter would throw those away permanently; a
bonus lets a strong enough cosine overrule it.

## The weight

`0.02`, against cosines whose top-20 spread is a few hundredths. Chosen on the
dev pair (ergodic-theory + brownian-motion) and then left alone: it minimises
their pooled GED@1 at 330, and gives the best pooled GED@1 over all six projects
too (755). The curve is flat from 0.02 to 0.5 (755 to 763), so this is a broad
optimum rather than a fitted point -- which is the only reason a single number
picked on two projects is worth trusting on the others.
"""

import numpy as np

#: Lean commands that introduce an object.
DEF_LIKE = frozenset(("def", "inductive", "structure", "abbrev", "instance",
                      "class", "ctor", "opaque", "axiom"))
#: Lean commands that assert something.
PROP_LIKE = frozenset(("theorem", "lemma"))

#: Blueprint environments that introduce an object.
DEF_NL = frozenset(("definition", "notation", "convention", "assumption"))
#: Blueprint environments that assert something.
PROP_NL = frozenset(("theorem", "lemma", "corollary", "proposition", "claim",
                     "fact", "sublemma", "subtheorem", "criterion",
                     "conjecture", "observation"))


def _base(kind):
    """`definition-intro` is a `definition`; everything else is itself."""
    k = str(kind).lower()
    return k[:-len("-intro")] if k.endswith("-intro") else k


def kind_bonus(nl_kind, lean_kind):
    """`(statements, declarations)` of +1 compatible, -1 incompatible, 0 unknown.

    An environment this module has no opinion about -- `remark`, `example`,
    `problem` -- scores 0 against everything, which leaves those rows exactly as
    the embedding ranked them rather than guessing.
    """
    lean = np.array([1 if _base(k) in DEF_LIKE else
                     (2 if _base(k) in PROP_LIKE else 0) for k in lean_kind])
    out = np.zeros((len(nl_kind), len(lean_kind)), dtype=np.float32)
    for i, kind in enumerate(nl_kind):
        base = _base(kind)
        if base in DEF_NL:
            out[i] = np.where(lean == 1, 1.0, np.where(lean == 2, -1.0, 0.0))
        elif base in PROP_NL:
            out[i] = np.where(lean == 2, 1.0, np.where(lean == 1, -1.0, 0.0))
    return out


def apply(cos, nl_kind, lean_kind, weight=0.02):
    """`cos + weight * kind_bonus`, the score matrix everything downstream reads.

    `weight = 0` returns the cosine untouched, so the prior can be ablated
    without a second code path.
    """
    cos = np.asarray(cos, dtype=np.float64)
    if not weight:
        return cos
    return cos + weight * kind_bonus(nl_kind, lean_kind)
