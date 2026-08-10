r"""Stage 4: the energy descent, with abstentions locked.

Vendored from `claude/scripts/energy_warmstart.py` and
`claude/scripts/energy_warm_abstain.py` so this package does not depend on the
research scratch tree. Arithmetic unchanged. The energy itself is the repository's
own `energy.model.EnergyModel`; what is reproduced here is (a) driving it from an
arbitrary score matrix rather than `p.cos`, (b) widening its shortlist so it can
represent the transport's seeds, and (c) never visiting a row the transport chose
to abstain on.

WHAT THIS STAGE IS. Not an optimiser to be improved and not a general refiner: a
RECALL-PRESERVING PRECISION FILTER. It receives roughly 2900 seed edges at 47.6%
precision and 82.3% recall and removes about 900, of which 94% are false. Measured
worth over the best single-stage threshold that is allowed to retune: +0.0131 F2.

WHY IT IS NOT REPLACED BY SOMETHING SMARTER, all measured:
  * a better MINIMISER buys nothing -- multi-start, basin-hopping and annealing
    move the energy by 0.024% and make F2 slightly WORSE, so the greedy descent
    already sits at its objective's optimum;
  * RETUNING its weights against final F2 under LOPO reselects the shipped
    defaults on four to six folds of six and scores 0.7585, below the control;
  * a LEARNED FILTER trained on the seed edges at the exact deployment prior is a
    better classifier (F1 0.7341 against 0.7117) and worse at the task
    (F2 0.7471), because it pays 83 true positives for 259 false ones;
  * a HUNGARIAN in its place scores 0.7444: it allocates but does not filter, and
    has no reason to drop an edge that is its row's best however weak.

Its abstentions are locked because the transport already made that decision with
better information: the dustbin comparison is per row and self-normalising, while
the energy's view of "predict nothing" is a cardinality price.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from sinkhorn._energy import data
from sinkhorn._energy.model import EnergyModel, State, Weights

from . import config


def _reverse_gap_k(p, cand, k):
    """`energy.data.reverse_gap` with the column-wise normalisation pinned to a
    given `k`, so widening the shortlist for a warm start does not silently
    change the term's scale for the slots that were already there."""
    k = min(k, p.n_nl)
    mu = p.cos.mean(axis=0, keepdims=True)
    sd = np.maximum(p.cos.std(axis=0, keepdims=True), 1e-6)
    colz = (p.cos - mu) / sd
    top = -np.partition(-colz, kth=k - 1, axis=0)[:k]
    best, kth = top.max(axis=0), top.min(axis=0)
    spread = np.maximum(best - kth, 1e-6)
    rows = np.arange(p.n_nl)[:, None]
    rg = (best[cand] - colz[rows, cand]) / spread[cand]
    return np.clip(rg, 0.0, 1.0).astype(np.float32)


class WarmModel(EnergyModel):
    """`EnergyModel` driven by an arbitrary score matrix, with the shortlist
    widened to contain the transport's chosen columns."""

    def __init__(self, p, w, S, must):
        q = dataclasses.replace(p, cos=np.ascontiguousarray(S, dtype=np.float32))
        self.p = q
        self.w = w
        k = min(w.top_k, q.n_fl)

        base = data.candidates(q, k)
        base_sets = [set(int(c) for c in base[i]) for i in range(q.n_nl)]
        extra = [[int(c) for c in sorted(must[i]) if int(c) not in base_sets[i]]
                 for i in range(q.n_nl)]
        self.n_outside = sum(len(e) for e in extra)
        n_extra = max((len(e) for e in extra), default=0)

        if n_extra == 0:
            cand = base
        else:
            wide = data.candidates(q, min(k + n_extra + 8, q.n_fl))
            cand = np.zeros((q.n_nl, k + n_extra), dtype=base.dtype)
            cand[:, :k] = base
            for i in range(q.n_nl):
                fill = extra[i][:]
                for c in wide[i]:                    # pad to a uniform width
                    c = int(c)
                    if len(fill) >= n_extra:
                        break
                    if c not in base_sets[i] and c not in fill:
                        fill.append(c)
                while len(fill) < n_extra:           # tiny corpora
                    fill.append(fill[-1] if fill else int(base[i, 0]))
                cand[i, k:] = fill[:n_extra]

        self.cand = np.ascontiguousarray(cand)
        self.k_norm = k
        self.width = self.cand.shape[1]
        self.z = data.zscore(q, self.cand)
        top = self.z[:, :1]
        spread = np.maximum(top - self.z[:, k - 1:k], 1e-6)
        self.gap = ((top - self.z) / spread).astype(np.float32)
        self.rgap = _reverse_gap_k(q, self.cand, k)
        self.kind = data.kind_agreement(q, self.cand)
        self.affinity = data.fl_affinity(q, self.cand, window=w.window)
        self._acache = {}
        self.neighbours = [[] for _ in range(q.n_nl)]
        for i, j in data.nl_edges(q):
            self.neighbours[i].append(j)
            self.neighbours[j].append(i)
        self.retune(w)

    def retune(self, w):
        self.w = w
        self.unary = (self.gap + w.gamma * self.rgap
                      - w.theta - w.beta * self.kind).astype(np.float64)
        return self


def _best_move(m, st, i, allow):
    """Best single move for statement `i`, restricted to the moves in `allow`."""
    k = m.width
    on = st.assign[i]
    best_d, best = 0.0, ()

    if "add" in allow:
        for s in range(k):
            if s in on:
                continue
            d = m.delta_add(st, i, s)
            if d < best_d - 1e-12:
                best_d, best = d, ("add", s)

    if "remove" in allow and len(on) > m.w.min_assign:
        for s in sorted(on):
            d = m.delta_remove(st, i, s)
            if d < best_d - 1e-12:
                best_d, best = d, ("remove", s)

    if "swap" in allow:
        for s in sorted(on):
            d_out = m.delta_remove(st, i, s)
            st.remove(m, i, s)
            for t in range(k):
                if t in st.assign[i]:
                    continue
                d = d_out + m.delta_add(st, i, t)
                if d < best_d - 1e-12:
                    best_d, best = d, ("swap", s, t)
            st.add(m, i, s)

    return best_d, best


def descend(m, st, active, allow=("add", "remove", "swap"), max_passes=12):
    """ICM descent restricted to `active` rows. Locked rows are never visited,
    so whatever they hold at entry (here: nothing) is what they keep.

    Visit order is least-confident-first, matching `energy.minimize`. The order
    is not load-bearing: eight different visit orders give bit-identical output.
    """
    order = (np.argsort(m.z[:, 0] - m.z[:, 1]) if m.z.shape[1] >= 2
             else np.arange(m.p.n_nl))
    for _ in range(max_passes):
        changed = 0
        for i in order:
            i = int(i)
            if not active[i]:
                continue
            for _ in range(m.width):
                d, mv = _best_move(m, st, i, set(allow))
                if not mv:
                    break
                if mv[0] == "add":
                    st.add(m, i, mv[1])
                elif mv[0] == "remove":
                    st.remove(m, i, mv[1])
                else:
                    st.remove(m, i, mv[1])
                    st.add(m, i, mv[2])
                changed += 1
        if changed == 0:
            break
    return st


def state_of(m, edge_sets):
    """An edge set (per row, column indices) as an energy `State`."""
    st = State([set() for _ in range(m.p.n_nl)], {})
    slot_of = [{int(c): s for s, c in enumerate(m.cand[i])}
               for i in range(m.p.n_nl)]
    for i, cols in enumerate(edge_sets):
        for c in cols:
            s = slot_of[i].get(int(c))
            if s is not None:
                st.add(m, i, s)
    return st


def pred_of(st, m):
    return [sorted(int(m.cand[i, s]) for s in slots)
            for i, slots in enumerate(st.assign)]


def refine(p, S, seed_sets):
    """The whole of stage 4: descend from the transport's seeds, abstentions
    locked, and return one list of column indices per statement."""
    w = Weights(min_assign=config.MIN_ASSIGN, lam_rel=config.LAM_REL,
                top_k=config.TOP_K)
    active = np.array([len(x) > 0 for x in seed_sets])
    m = WarmModel(p, w, S, seed_sets)
    st = descend(m, state_of(m, seed_sets), active)
    return pred_of(st, m)
