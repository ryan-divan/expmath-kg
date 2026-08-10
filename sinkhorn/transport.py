r"""Stage 2-3: entropic partial optimal transport with dustbins, and the rule
that reads a decision out of the plan.

Vendored from `claude/scripts/ot_plan_extract.py` so this package does not depend
on the research scratch tree. The arithmetic is unchanged.

THE CONSTRUCTION. Augment the score matrix with one extra row and column, both
filled with the dustbin price `z` (Sarlin et al., SuperGlue, CVPR 2020), divide by
`eps`, and run Sinkhorn in the log domain (Cuturi, NeurIPS 2013). The dustbin
column is "this statement matches nothing"; the dustbin row is "this declaration
goes unused", which is the overwhelming default when there are 4742 declarations
against 602 statements.

THE EXTRACTION RULE, which is the part that matters:

    keep column c for statement i   iff   P[i,c] > gamma * P[i,dustbin]

The dustbin mass is that statement's OWN reference level, computed by the Sinkhorn
iteration rather than supplied, so one comparison yields BOTH abstention (nothing
clears the bar -> empty set) and MULTIPLICITY (several clear it -> several
declarations), with no argmax, no second round and no per-project threshold. The
absolute-versus-relative threshold problem that forces hand-tuned rules elsewhere
in this repository is solved structurally here by the transport constraint.

WHAT COUPLES THE ROWS. Writing `logP[i,c] = S[i,c]/eps + u_i + v_c`, the rule
above is equivalent to `S[i,c] > z + eps*(log gamma - (v_c - v_bin))`. The row
potential `u_i` CANCELS; every cross-statement effect arrives through `v_c`, a
per-column price the iteration sets from aggregate demand. That is competition
through the marginal, and it needs no relation between statements -- which is why
this survives the exclusion of the blueprint's `\uses` edges. Measured worth of
that coupling against a flat global threshold: +0.0135 F2, CI [+0.0086, +0.0187].
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from . import config


def plan(S, z=config.Z, row_mass=config.ROW_MASS, eps=config.EPS,
         iters=config.ITERS):
    """Log-domain Sinkhorn with dustbins. Returns log P of shape (n+1, m+1)."""
    S = np.asarray(S, dtype=np.float64)
    n, m = S.shape
    M = np.full((n + 1, m + 1), z, dtype=np.float64)
    M[:n, :m] = S
    M = M / eps
    # rows carry `row_mass`; the dustbin row absorbs whatever is left over
    log_a = np.concatenate([np.full(n, np.log(row_mass)), [np.log(m)]])
    log_b = np.concatenate([np.zeros(m), [np.log(n * row_mass)]])
    tot = max(logsumexp(log_a), logsumexp(log_b))
    log_a = log_a - logsumexp(log_a) + tot
    log_b = log_b - logsumexp(log_b) + tot
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    for _ in range(iters):
        u = log_a - logsumexp(M + v[None, :], axis=1)
        v = log_b - logsumexp(M + u[:, None], axis=0)
    return M + u[:, None] + v[None, :]


def extract(logP, n, m, gamma=config.GAMMA, cap=config.CAP,
            exclusive=config.EXCLUSIVE):
    """Every column whose plan mass beats `gamma` times its row's dustbin mass.

    Returns one list of column indices per statement; an empty list is an
    abstention, several entries are genuine multiplicity.
    """
    bar = logP[:n, m] + np.log(max(gamma, 1e-12))
    out = [[] for _ in range(n)]
    for i in range(n):
        win = np.flatnonzero(logP[i, :m] > bar[i])
        if len(win) == 0:
            continue
        if len(win) > cap:
            win = win[np.argsort(-logP[i, win])[:cap]]
        out[i] = [int(c) for c in win]
    if not exclusive:
        return out
    # one statement per declaration: the highest-mass claimant keeps it
    owner, best = {}, {}
    for i, cs in enumerate(out):
        for c in cs:
            if c not in best or logP[i, c] > best[c]:
                best[c], owner[c] = logP[i, c], i
    return [[c for c in cs if owner.get(c) == i] for i, cs in enumerate(out)]


def seeds(S, **kw):
    """`plan` then `extract`, the two stages that precede the energy descent."""
    S = np.asarray(S, dtype=np.float64)
    n, m = S.shape
    lp = plan(S, z=kw.pop("z", config.Z), row_mass=kw.pop("row_mass",
                                                          config.ROW_MASS))
    return extract(lp, n, m, **kw), lp
