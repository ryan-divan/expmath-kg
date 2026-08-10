"""The energy.

A prediction is a set of edges ``x subset {0..n_nl} x {0..n_fl}``, written as
binaries ``x[i][c] in {0,1}``.  Restricted to a per-row candidate shortlist, the
energy is

    E(x) = sum_i sum_{c in x_i}
             ( gap[i,c] + gamma*rgap[i,c] - theta - beta*kind[i,c] )     (1) data
         + mu     * sum_i  max(0, |x_i| - 1)                             (2) cardinality
         + lam_col* sum_c  max(0, |x^c| - 1)                             (3) competition
         - lam_coh* sum_i  sum_{c in x_i, c != h_i}  A(c, h_i)           (4) coherence
         - lam_rel* sum_{(i,j) in E_NL}  A(h_i, h_j)                     (5) relational

where ``h_i`` is statement ``i``'s **head**: the best-scoring declaration it
currently holds.  The prediction is ``argmin E``.  Each term says one thing:

**(1) data** -- an edge's own evidence, read in *both* directions.
``gap[i,c]`` is how far declaration ``c`` falls behind the best declaration for
statement ``i``, rescaled so 0 is the row's top hit and 1 is its rank-``top_k``
hit; ``rgap[i,c]`` is the same margin down the column, how far statement ``i``
falls behind the best statement for declaration ``c``
(:func:`energy.data.gap`, :func:`energy.data.reverse_gap`).  An edge is worth
having when the two together fall under ``theta``.

Both directions are here because this is a *matching* and a match has to be
justified from both sides.  The forward direction alone cannot distinguish the
declaration that formalises a statement from the declaration sitting next to it
in the same file -- same topic, same vocabulary, near-identical cosine.  The
reverse direction can: the neighbour has a blueprint statement of its own and
ranks that one first.  Writing both as *relative* margins rather than absolute
scores is what lets one constant mean the same thing in two projects.  ``beta``
tilts by whether the blueprint environment and the Lean kind are both
definitional or both assertional.

**(2) cardinality** -- the *first* declaration for a statement is free, every
one after it costs ``mu``.  This is what makes the scheme a multi-assignment
rather than a threshold: a second declaration has to beat a strictly higher bar
than the first, so a statement is only split when the evidence for splitting is
real.  Most statements have one declaration; the model should have to be
persuaded out of that.

**(3) competition** -- a declaration claimed by a second statement costs
``lam_col``.  This is Hungarian assignment relaxed from a constraint to a price:
a declaration already spoken for by a better-matching statement is evidence
against this one, but not proof, and a few declarations genuinely do formalise
two blueprint statements.  A hard one-to-one constraint cannot express that.

**(4) coherence** -- a second declaration assigned to a statement should be
related to that statement's head (adjacent in the corpus, same module, shared
name stem).  Without this, term (2) is a bare count penalty and the second
declaration it admits is just the runner-up on cosine -- usually a near-duplicate
of the first by topic, not its companion.  With it, splitting is cheap exactly
where the candidates look like ``foo`` / ``foo_aux`` and expensive where they look
like two unrelated theorems.

**(5) relational** -- if the blueprint says statement ``i`` uses statement ``j``,
then ``i``'s head should be related to ``j``'s.  This is the only term that reads
the informal document's own structure, and the only one that can move a row for a
reason that is not about that row's own scores.

**Why both are anchored to the head rather than summed over all pairs.**  The
star form is not a simplification, it is what keeps the energy bounded.  Written
as a sum over all co-assigned pairs, the coherence reward grows as ``C(n,2)``
while its price (2) grows as ``n``, so any run of mutually adjacent declarations
is worth taking entirely: measured, that version predicts 7478 edges against 962
true ones on the dev pair (F2 0.406, precision 0.123) -- it does not overfit, it
diverges.  Anchoring to the head makes both terms linear in ``|x_i|``, so an
extra declaration can earn at most ``lam_coh`` however many companions it has,
and the model has to keep paying ``mu + gap`` for each one.  It is also the
better statement of the belief: companions are judged against the statement's
primary formalisation, not against each other.

(4) and (5) are attractive and (3) is repulsive, so the energy is not submodular
and the minimum is not exactly reachable; :mod:`energy.minimize` descends to a
local one, which is what "basic scheme" means here.  Every term is computable on
a blueprint with no ``\\lean{}`` annotations at all -- nothing below reads truth.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import data
from .data import Project


@dataclass(frozen=True)
class Weights:
    """Energy coefficients, all on the same scale: fractions of a row's shortlist
    score spread (see :func:`energy.data.gap`).

    **These defaults were NOT selected against the answer key.**  Doing so would
    fit a constant that is unavailable exactly when the pipeline is needed --
    on a blueprint with no ``\\lean{}`` at all.  They are set by design, from the
    scale the terms are written in and from one piece of domain knowledge that
    holds before any annotation is read: a blueprint statement usually names one
    declaration and occasionally two or three, so a scheme predicting far more
    than ~1.2 declarations per statement is mis-set regardless of its score.

    They are read as one sentence: *a second declaration is admissible when it
    is within ``theta`` of the statement's best, the declaration itself agrees
    that this is its statement, and it costs ``mu`` for the split.*

    * ``theta = 0.10`` -- the allowance for a companion that the reverse
      direction fully corroborates.  This is the one constant with a calibration
      rather than a pure design argument, and the calibration reads no labels:
      it is chosen so the scheme *predicts* about 1.2 declarations per
      statement, matching the domain fact above.  Measured on the dev pair it
      predicts 1.26 and 1.25 -- the agreement between two projects at one
      constant is the evidence that a relative margin transfers, and it is
      checkable on a blueprint with no annotations at all.
    * ``gamma = 0.35`` -- the price of the reverse direction *not* corroborating,
      set larger than ``theta`` so that a companion whose declaration prefers
      some other statement cannot be bought at all, however close its cosine.
      This is the term that separates a genuine co-formalisation from the
      lemma next to it in the same file.
    * ``mu = 0.10`` -- one ``theta``, charged again for each declaration after the
      first, so the second must be a near-tie and the third dearer still.
    * ``lam_coh = 0.15`` -- a structural top-up, not a licence: a fully coherent
      companion (``A = 1``) widens the allowance by 0.15 and a same-module-only
      one (``A = 0.25``) by 0.04.
    * ``lam_col = 0.10`` -- one ``mu``: taking a declaration another statement
      already holds costs the same as taking a second declaration.
    * ``beta = 0.05`` and ``lam_rel = 0.03`` -- tilts, a quarter of ``theta`` and
      below, deliberately too small to overturn the data term on their own.

    ``energy/evaluate.py --sweep`` measures the sensitivity of each; those curves
    are reported in the README as *diagnosis* -- where the loss is -- and not as
    a selection procedure.
    """

    theta: float = 0.10     # admissible shortfall, when both directions agree
    gamma: float = 0.35     # price of the reverse direction not corroborating
    beta: float = 0.05      # kind-agreement bonus
    mu: float = 0.10        # price of each declaration after the first
    lam_col: float = 0.10   # price of a declaration claimed twice
    lam_coh: float = 0.15   # reward for co-assigned declarations being related
    lam_rel: float = 0.03   # reward for \uses-linked statements landing near each other

    top_k: int = 20         # candidate shortlist size
    window: int = 4         # corpus-adjacency window for the affinity
    min_assign: int = 1     # every statement keeps at least this many declarations


class EnergyModel:
    """Precomputed terms of the energy for one project, in *slot* coordinates.

    Row ``i`` has ``top_k`` candidate slots; slot ``s`` of row ``i`` is column
    ``cand[i, s]``.  Working in slots keeps every array dense and rectangular.
    """

    def __init__(self, p: Project, w: Weights):
        self.p = p
        self.w = w
        self.cand = data.candidates(p, w.top_k)
        self.z = data.zscore(p, self.cand)
        self.gap = data.gap(self.z)
        self.rgap = data.reverse_gap(p, self.cand)
        self.kind = data.kind_agreement(p, self.cand)
        # (1) data term, per slot, fully precomputed.
        self.unary = (self.gap + w.gamma * self.rgap
                      - w.theta - w.beta * self.kind).astype(np.float64)
        self.affinity = data.fl_affinity(p, self.cand, window=w.window)
        self._acache: dict[tuple[int, int], float] = {}
        # (5) needs each row's \uses neighbours in both directions.
        self.neighbours: list[list[int]] = [[] for _ in range(p.n_nl)]
        for i, j in data.nl_edges(p):
            self.neighbours[i].append(j)
            self.neighbours[j].append(i)

    # -- affinity, memoised ------------------------------------------------
    def A(self, c: int, d: int) -> float:
        if c == d:
            return 0.0
        key = (c, d) if c < d else (d, c)
        v = self._acache.get(key)
        if v is None:
            v = self.affinity(key[0], key[1])
            self._acache[key] = v
        return v

    # -- head --------------------------------------------------------------
    @staticmethod
    def head(slots) -> int | None:
        """The row's head slot: the lowest slot index it holds, i.e. its best
        candidate by cosine.  ``None`` for a statement holding nothing."""
        return min(slots) if slots else None

    # -- energy pieces -----------------------------------------------------
    def row_energy(self, i: int, slots) -> float:
        """Terms (1), (2) and (4) for statement ``i`` alone, from scratch.

        Everything row-local goes through here rather than being differenced by
        hand, so a move's delta is exactly ``after - before`` by construction and
        cannot drift out of step with :meth:`total`.  ``|x_i|`` is single digits,
        so recomputing is cheaper than the bookkeeping it replaces.
        """
        if not slots:
            return 0.0
        w = self.w
        e = sum(self.unary[i, s] for s in slots)
        e += w.mu * (len(slots) - 1)
        h = min(slots)
        ch = int(self.cand[i, h])
        for s in slots:
            if s != h:
                e -= w.lam_coh * self.A(int(self.cand[i, s]), ch)
        return float(e)

    def rel_energy(self, state: "State", i: int, j: int) -> float:
        """Term (5) for the single ``\\uses`` edge ``(i, j)``."""
        hi, hj = self.head(state.assign[i]), self.head(state.assign[j])
        if hi is None or hj is None:
            return 0.0
        return -self.w.lam_rel * self.A(int(self.cand[i, hi]), int(self.cand[j, hj]))

    def total(self, state: "State") -> float:
        """Full recomputation of ``E``."""
        e = sum(self.row_energy(i, slots) for i, slots in enumerate(state.assign))
        e += self.w.lam_col * sum(max(0, n - 1) for n in state.col_load.values())
        seen: set[tuple[int, int]] = set()
        for i, nbrs in enumerate(self.neighbours):
            for j in nbrs:
                key = (i, j) if i < j else (j, i)
                if key not in seen:
                    seen.add(key)
                    e += self.rel_energy(state, i, j)
        return e

    # -- move deltas -------------------------------------------------------
    def _col_delta(self, state: "State", c: int, sign: int) -> float:
        """Change in term (3) from a column's load moving by ``sign`` (+-1)."""
        load = state.col_load.get(c, 0)
        return self.w.lam_col * (max(0, load + sign - 1) - max(0, load - 1))

    def _delta(self, state: "State", i: int, apply, revert) -> float:
        """Exact ``E`` change of a row-``i`` mutation, by differencing the
        affected terms around it.  ``apply`` performs the mutation, ``revert``
        undoes it; the state is left exactly as it was found."""
        before_row = self.row_energy(i, state.assign[i])
        before_rel = sum(self.rel_energy(state, i, j) for j in self.neighbours[i])
        apply()
        after_row = self.row_energy(i, state.assign[i])
        after_rel = sum(self.rel_energy(state, i, j) for j in self.neighbours[i])
        revert()
        return (after_row - before_row) + (after_rel - before_rel)

    def delta_add(self, state: "State", i: int, s: int) -> float:
        """Change in ``E`` from setting slot ``(i, s)`` to 1.  Assumes it is 0."""
        c = int(self.cand[i, s])
        d = self._col_delta(state, c, +1)
        return d + self._delta(state, i,
                               lambda: state.assign[i].add(s),
                               lambda: state.assign[i].discard(s))

    def delta_remove(self, state: "State", i: int, s: int) -> float:
        """Change in ``E`` from setting slot ``(i, s)`` to 0.  Assumes it is 1."""
        c = int(self.cand[i, s])
        d = self._col_delta(state, c, -1)
        return d + self._delta(state, i,
                               lambda: state.assign[i].discard(s),
                               lambda: state.assign[i].add(s))


@dataclass
class State:
    """A candidate solution: which slots are on, and how loaded each column is."""

    assign: list[set[int]]
    col_load: dict[int, int]

    @classmethod
    def top1(cls, m: EnergyModel) -> "State":
        """Every statement takes its best-cosine declaration.

        Deliberately the *baseline prediction* as the starting point, so the
        descent can only improve on it and any gain is attributable to the
        energy rather than to a lucky initialisation.
        """
        assign = [{0} for _ in range(m.p.n_nl)]
        load: dict[int, int] = {}
        for i in range(m.p.n_nl):
            c = int(m.cand[i, 0])
            load[c] = load.get(c, 0) + 1
        return cls(assign, load)

    @classmethod
    def empty(cls, m: EnergyModel) -> "State":
        return cls([set() for _ in range(m.p.n_nl)], {})

    def add(self, m: EnergyModel, i: int, s: int) -> None:
        self.assign[i].add(s)
        c = int(m.cand[i, s])
        self.col_load[c] = self.col_load.get(c, 0) + 1

    def remove(self, m: EnergyModel, i: int, s: int) -> None:
        self.assign[i].discard(s)
        c = int(m.cand[i, s])
        n = self.col_load.get(c, 0) - 1
        if n <= 0:
            self.col_load.pop(c, None)
        else:
            self.col_load[c] = n

    def edges(self, m: EnergyModel) -> list[np.ndarray]:
        """Per row, the predicted column indices, sorted."""
        return [np.sort(np.array([m.cand[i, s] for s in sorted(slots)], dtype=np.int64))
                for i, slots in enumerate(self.assign)]


def ablate(w: Weights, term: str) -> Weights:
    """``w`` with one term switched off, for the ablation table."""
    off = {
        "reverse": {"gamma": 0.0},
        "kind": {"beta": 0.0},
        "cardinality": {"mu": 0.0},
        "competition": {"lam_col": 0.0},
        "coherence": {"lam_coh": 0.0},
        "relational": {"lam_rel": 0.0},
    }
    if term not in off:
        raise KeyError(f"unknown term {term!r}; have {sorted(off)}")
    return replace(w, **off[term])
