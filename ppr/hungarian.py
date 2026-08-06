r"""Anchors by global assignment instead of per-row cosine rank.

The cosine top-k is chosen one statement at a time, so nothing stops twenty
statements from all claiming the same conspicuous declaration. A blueprint is
not like that: broadly, one statement is formalised by its own declaration, and
a declaration that is *already spoken for* by a better-matching statement is
evidence **against** this one.

The Hungarian algorithm imposes exactly that. On cost `-cos` it finds the
one-to-one assignment maximising total similarity, so a statement whose greedy
favourite is claimed by a stronger claimant is pushed to its next-best -- which
is often the right one.

## Why this matters beyond accuracy

`1 / cosine-rank` seeds make the PPR seed vector a monotone function of the
cosine ranking, so the walk re-reports the retriever and the fusion term is
inert (see :mod:`ppr.search`). An assignment ordering is **not** a function of
any single row: it depends on every other statement's claims. It is the first
anchor ordering in this package that can disagree with the cosine for a reason.

## k rounds, and the masking that matters

Round 1 is one assignment. For round 2 each statement must be barred from the
column it already took -- and *how* you bar it decides whether this works:

* `mode="perrow"` (default) forbids column `c` **to statement `i` only**. Other
  statements may still be assigned it.
* `mode="global"` removes `c` from the pool entirely.

`global` is the tempting reading and it is a trap. A declaration claimed in
round 1 by the wrong statement is gone for good, so recall *saturates*: on pfr
it sticks at 0.750 from k=5 onward while the cosine reaches 0.931, and on
brownian-motion at 0.801 against 0.993. `perrow` keeps the competition but not
the theft, and then beats the cosine at k=1 on four of five projects
(pfr +0.056, brownian-motion +0.040, carleson +0.021, ergodic-theory +0.010)
without losing at larger k.

Both are kept because the contrast is the whole lesson: the gain comes from
*competition*, not from exclusivity.

Cost is a few tenths of a second for k=15 on these matrices. `scipy`'s
`linear_sum_assignment` handles the rectangular case directly -- statements are
far fewer than declarations, so every statement gets a distinct column.

If `k` grows towards the number of declarations the rounds eventually become
infeasible -- every remaining row wants a column another row also needs -- and
:func:`k_assignments` stops there rather than raising, leaving short rows for
:func:`anchors` to fill from the cosine.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def k_assignments(cos, k=15, mode="perrow"):
    """`k` rounds of Hungarian assignment on `-cos`. Returns one column list per row.

    `cos` is `(statements, declarations)`. Row `i`'s list is its assigned column
    per round, best round first, and is `k` long unless the pool ran out.
    """
    if mode not in ("perrow", "global"):
        raise ValueError(f"mode must be perrow or global, not {mode!r}")
    cos = np.asarray(cos, dtype=np.float64)
    q, n = cos.shape
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")

    work = -cos.copy()                      # Hungarian minimises
    alive = np.ones(n, dtype=bool)
    out = [[] for _ in range(q)]
    for _ in range(min(k, n)):
        index = np.flatnonzero(alive) if mode == "global" else np.arange(n)
        if len(index) == 0:
            break
        try:
            rows, cols = linear_sum_assignment(work[:, index])
        except ValueError:
            # Infeasible: every remaining row needs a column that some other row
            # also needs. Happens when `k` approaches the number of declarations
            # -- each statement has barred most of the pool for itself. Stop
            # here with what has been assigned; `anchors(fill=True)` tops the
            # short rows up from the cosine order.
            break
        for r, c in zip(rows, cols):
            column = int(index[c])
            out[r].append(column)
            if mode == "global":
                alive[column] = False
            else:
                # Barred for this statement only; still open to every other.
                work[r, column] = np.inf
    return [np.array(v, dtype=np.int64) for v in out]


def anchors(cos, k=15, mode="perrow", fill=True):
    """`k_assignments`, optionally topped up from the cosine ranking.

    A statement can come out of `k` rounds with fewer than `k` columns when the
    pool is exhausted (`mode="global"` on a small project). With `fill`, the gap
    is closed from that row's own cosine order, so downstream code can rely on
    every row having `k` candidates.
    """
    got = k_assignments(cos, k=k, mode=mode)
    if not fill:
        return got
    cos = np.asarray(cos)
    out = []
    for i, have in enumerate(got):
        if len(have) >= k:
            out.append(have[:k])
            continue
        seen = set(int(c) for c in have)
        extra = [int(c) for c in np.argsort(-cos[i], kind="stable")
                 if int(c) not in seen][:k - len(have)]
        out.append(np.concatenate([have, np.array(extra, dtype=np.int64)]))
    return out
