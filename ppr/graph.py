r"""The precedes/succeeds graph over Lean declarations.

The PPR slide runs its random walk on "the graph". The obvious candidate here
is the `DEPENDS_ON` dependency graph, and it is deliberately *not* what this
builds. Two reasons:

* A dependency edge points at what a proof *uses* -- overwhelmingly `Mathlib`
  and the project's own infrastructure. Walking it drags probability towards
  whatever is most depended-upon, which is the least specific declaration
  available. It is a popularity graph wearing a relevance costume.
* Source order is a *human* signal that the dependency graph throws away. A
  blueprint statement is formalised as a run of consecutive declarations --
  the definition, then its lemma, then the theorem -- because that is how
  someone writes a file. Neighbouring declarations are about the same thing,
  which is exactly the smoothness assumption a diffusion needs.

So the node set is the same (one node per matrix column) and the edges are
`decl-000007 -> decl-000008`: predecessor and successor within a module,
recovered from the trailing number of the uid (:mod:`ppr.order`).

## Gaps

Compiler-generated declarations are filtered out of the corpus but keep their
positions, so consecutive *kept* declarations usually differ by more than 1
(gap 1 on ~0.65 of pairs; median 1, p90 3-4, occasional 40). The hole is nearly
always the previous declaration's own `._simp_*`/`.eq_*` lemmas, so a gap is
weak evidence of distance, not of a topic change. The default therefore links
every kept-consecutive pair at full weight. `gap_decay` exists for the opposite
view -- weight `1 / gap**decay` -- and `max_gap` cuts the chain outright where
the hole is large enough to suspect the two really are unrelated. Neither is on
by default, because turning them on is a claim about the data that the gap
distribution does not support.

Modules are never linked to each other: a file boundary is a real topic break,
and a spurious edge there would let probability leak between subjects. The
result is a disjoint union of paths -- so cheap that the whole graph fits in a
few thousand nonzeros and every operation below is effectively free.
"""

import numpy as np
import scipy.sparse as sp


def sequence_graph(module, position, gap_decay=0.0, max_gap=0, direction="both"):
    """Adjacency over declarations wired by source order within each module.

    `module` and `position` are per-column arrays from :func:`ppr.order.load_order`.
    Columns whose position is negative (an unparsable uid) become isolated nodes
    rather than being dropped, so the matrix stays square in the column space.

    * `direction="succ"` -- only `i -> next(i)`; `"pred"` -- only the reverse;
      `"both"` (default) -- symmetric, the union of the two.
    * `gap_decay > 0` -- weight an edge `1 / gap**gap_decay` instead of 1.
    * `max_gap > 0` -- drop edges spanning more than that many positions.

    Returns a CSR matrix of shape `(n, n)`, float64.
    """
    n = len(position)
    position = np.asarray(position, dtype=np.int64)
    module = np.asarray(module, dtype=object)

    order = {}
    for i in range(n):
        if position[i] >= 0:
            order.setdefault(str(module[i]), []).append(i)

    rows, cols, vals = [], [], []
    for members in order.values():
        members.sort(key=lambda i: position[i])
        for a, b in zip(members, members[1:]):
            gap = int(position[b] - position[a])
            if gap <= 0:                       # two declarations at one position
                continue
            if max_gap and gap > max_gap:
                continue
            w = 1.0 / gap ** gap_decay if gap_decay else 1.0
            if direction in ("succ", "both"):
                rows.append(a); cols.append(b); vals.append(w)
            if direction in ("pred", "both"):
                rows.append(b); cols.append(a); vals.append(w)

    if direction not in ("succ", "pred", "both"):
        raise ValueError(f"direction must be succ, pred or both, not {direction!r}")

    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    return A.tocsr()


def transition_matrix(A):
    """Row-stochastic `P` from `A`, plus the mask of dangling (empty) rows.

    Returns `(P, dangling)`. Dangling rows stay all-zero here; where their mass
    goes is the walk's decision, not the graph's -- see :func:`ppr.search.pagerank`.
    """
    degree = np.asarray(A.sum(axis=1)).ravel()
    dangling = degree == 0
    inv = np.zeros_like(degree)
    np.divide(1.0, degree, out=inv, where=~dangling)
    return sp.diags(inv) @ A, dangling


def normalized_adjacency(A, kind="rw"):
    r"""The averaging operator `S` behind the Laplacian `L = I - S`.

    `kind="rw"` (default) is `D^{-1} A`, with a **self-loop on every isolated
    node**. `kind="sym"` is `D^{-1/2} A D^{-1/2}`.

    The default is the random-walk form for a reason that matters here rather
    than on aesthetic grounds: **it preserves constants**, and a cosine row is
    mostly constant. Every row of `D^{-1} A` sums to 1, so smoothing leaves a
    flat vector exactly where it was and only acts on genuine local differences.

    `D^{-1/2} A D^{-1/2}` does not: its row sums run from 0 (isolated) through
    1 (interior of a chain) to 1.414 (a chain endpoint next to an interior
    node). Against a cosine row whose mean is comparable to its spread, that
    swing alone displaces a node by around half a standard deviation -- so the
    smoothed ranking partly encodes *where in its file* a declaration sits.
    That is degree noise wearing the reranker's name.

    The self-loop matters for the same reason. Without it an isolated node's
    row is zero, the fixed point gives it `x / (1 + lam)` while its constant
    neighbours keep `x`, and the 31 singleton modules of ergodic-theory get
    pushed down the ranking for having no neighbours. With it they are left
    exactly alone, which is the honest treatment of no evidence.
    """
    if kind not in ("rw", "sym"):
        raise ValueError(f"kind must be rw or sym, not {kind!r}")
    degree = np.asarray(A.sum(axis=1)).ravel()
    if kind == "sym":
        with np.errstate(divide="ignore"):
            inv_sqrt = np.where(degree > 0, 1.0 / np.sqrt(degree), 0.0)
        D = sp.diags(inv_sqrt)
        return (D @ A @ D).tocsr()

    isolated = degree == 0
    inv = np.zeros_like(degree)
    np.divide(1.0, degree, out=inv, where=~isolated)
    S = (sp.diags(inv) @ A).tocsr()
    if isolated.any():
        S = S + sp.diags(isolated.astype(np.float64))
    return S.tocsr()


def summarize(A, module):
    """Shape of the graph, for a log line rather than for a decision."""
    A = A.tocsr()
    degree = np.asarray((A != 0).sum(axis=1)).ravel()
    modules = {}
    for m in module:
        modules[str(m)] = modules.get(str(m), 0) + 1
    sizes = np.array(sorted(modules.values()))
    return {"nodes": A.shape[0], "edges": int(A.nnz),
            "isolated": int((degree == 0).sum()),
            "modules": len(modules),
            "median_module": int(np.median(sizes)) if len(sizes) else 0,
            "largest_module": int(sizes.max()) if len(sizes) else 0}
