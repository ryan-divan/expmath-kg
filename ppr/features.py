r"""Edge features for the declaration-to-declaration walk matrix.

The walk needs an opinion about which declarations belong together. Six
independent signals are available, each cheap, each wrong in a different way:

    direct        A cites B                             very sparse, very precise
    overlap       A and B cite the same lemmas          topic-level
    embedding     LeanFinder cosine between A and B     the retriever's own view
    containment   A's name tokens contain B's           `covMatrix` < `covMatrix_apply`
    keyword       A and B share exact name tokens       IDF-discounted
    proximity     same module, close in source order    generalises the sequence graph

Each returns a sparse symmetric matrix over the matrix columns, and
:func:`combine` sums them with per-feature weights. Nothing here reads the
answer key.

## Two rules every feature obeys

**Capped.** Each keeps only the `top_m` strongest neighbours per declaration
(default 10). Without it, `keyword` alone connects everything that shares the
token `of` and the walk drains into hubs.

**Scaled.** Raw feature values are not comparable -- a shared-dependency count
runs to 60, a cosine sits in [0, 1], a containment is a ratio. Each matrix is
divided by its own median nonzero, so a *typical* edge of every feature weighs
about 1 and the per-feature weights in :class:`ppr.search.Config` mean what they
look like they mean. The median is a property of the feature, not of the labels.

## On the name tokens

`MeasureTheory.SimpleFunc.IndexedPartition` splits on dots, underscores and
camelCase humps. Only the **last dotted component** is used: the namespace is
real topic signal but it is almost exactly the `proximity` feature already, and
counting it twice would just re-weight module membership under another name.

`keyword` discounts a token by how many declarations carry it, because the
common ones are `of`, `is`, `eq`, `le`, `mem` -- grammar, not subject matter.
`containment` is asymmetric before symmetrisation (`covMatrix` is contained in
`covMatrix_apply`, not the reverse) and defaults to requiring the longer name to
be underscore-separated, which is where the relation actually means something.
"""

import os
import re

import numpy as np
import scipy.sparse as sp

from .deps import incidence, shared_counts

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
INDEX_DIR = os.path.join(ROOT, "lean-finder", "data")

FEATURES = ("direct", "overlap", "embedding", "containment", "keyword", "proximity")

#: Split on dots, underscores, digits-as-boundaries and camelCase humps.
_SPLIT = re.compile(r"[_\W]+|(?<=[a-z0-9])(?=[A-Z])")


def cap(A, top_m):
    """Keep each row's `top_m` largest entries, then symmetrise with `maximum`.

    Symmetrising after the cap rather than before means an edge kept from either
    endpoint survives, so nothing is silently cut off from a neighbour that
    ranked it highly.
    """
    A = A.tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    if top_m and A.nnz:
        rows, cols, vals = [], [], []
        for i in range(A.shape[0]):
            lo, hi = A.indptr[i], A.indptr[i + 1]
            idx, val = A.indices[lo:hi], A.data[lo:hi]
            if len(idx) > top_m:
                pick = np.argpartition(-val, top_m - 1)[:top_m]
                idx, val = idx[pick], val[pick]
            rows.append(np.full(len(idx), i)); cols.append(idx); vals.append(val)
        A = sp.coo_matrix((np.concatenate(vals),
                           (np.concatenate(rows), np.concatenate(cols))),
                          shape=A.shape).tocsr()
    return A.maximum(A.T)


def scale(A):
    """Divide by the median nonzero, so a typical edge of any feature weighs ~1."""
    A = A.tocsr()
    if not A.nnz:
        return A
    median = float(np.median(np.abs(A.data)))
    return A * (1.0 / max(median, 1e-12))


def tokens(name, last_component=True):
    """Lowercased name tokens, shorter than two characters dropped."""
    text = str(name)
    if last_component and "." in text:
        text = text.rsplit(".", 1)[1]
    return {t.lower() for t in _SPLIT.split(text) if len(t) > 1}


# --------------------------------------------------------------------------
# The six
# --------------------------------------------------------------------------

def direct(project, modules, names, top_m=10, **kw):
    """A cites B, for B inside this project. Sparse and precise; weak alone.

    Cross-project references (Mathlib, Init) have no column and are dropped --
    they are what `overlap` is for.
    """
    from .deps import load_reference_sets, resolve_project_dir

    project_dir, _ = resolve_project_dir(modules)
    refs = load_reference_sets(project_dir, field=kw.get("field", "combined"))
    where = {(str(m), str(n)): i for i, (m, n) in enumerate(zip(modules, names))}

    rows, cols = [], []
    for i, (m, n) in enumerate(zip(modules, names)):
        for r in refs.get((str(m), str(n))) or ():
            j = where.get((str(r[0]), str(r[1])))
            if j is not None and j != i:
                rows.append(i); cols.append(j)
    A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)),
                      shape=(len(names), len(names))).tocsr()
    return cap(A, top_m)


def overlap(project, modules, names, top_m=10, min_shared=2, metric="count", **kw):
    """A and B cite the same lemmas. See :mod:`ppr.deps`."""
    M = incidence(project, modules, names, field=kw.get("field", "combined"),
                  verbose=kw.get("verbose", True))
    return cap(shared_counts(M, min_shared=min_shared, top_m=top_m, weight=metric), top_m)


def embedding(project, modules, names, top_m=10, index_dir=INDEX_DIR, chunk=1024, **kw):
    """LeanFinder cosine between declarations.

    The document vectors are already built and L2-normalised in the project's
    FAISS index (`IndexFlatIP`), and index row *c* is matrix column *c* by the
    same construction `export_matrices.py` relies on, so this is a matmul --
    no model, no re-encoding. Only the top `top_m` per row is kept, in chunks,
    because the full product is dense by definition.
    """
    import faiss

    path = os.path.join(index_dir, project + ".index")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no FAISS index at {path}")
    ix = faiss.read_index(path)
    n = len(names)
    if ix.ntotal != n:
        raise ValueError(f"{project}: index has {ix.ntotal} vectors against "
                         f"{n} columns -- they do not belong together")
    V = ix.reconstruct_n(0, n).astype(np.float32)
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)

    rows, cols, vals = [], [], []
    k = min(top_m + 1, n)                       # +1: a vector's best match is itself
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        sim = V[start:stop] @ V.T
        for local in range(stop - start):
            i = start + local
            sim[local, i] = -np.inf
            pick = np.argpartition(-sim[local], k - 1)[:k]
            pick = pick[sim[local, pick] > 0]   # a negative cosine is not an edge
            rows.append(np.full(len(pick), i)); cols.append(pick)
            vals.append(sim[local, pick].astype(np.float64))
    if not rows:
        return sp.csr_matrix((n, n))
    A = sp.coo_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsr()
    return cap(A, top_m)


def _token_matrix(names, last_component=True):
    """Sparse (declarations x distinct tokens) membership, plus the token sets."""
    sets = [tokens(n, last_component) for n in names]
    vocab, rows, cols = {}, [], []
    for i, s in enumerate(sets):
        for t in s:
            j = vocab.setdefault(t, len(vocab))
            rows.append(i); cols.append(j)
    M = sp.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                      shape=(len(names), max(len(vocab), 1))).tocsr()
    return M, sets


def containment(project, modules, names, top_m=10, require_underscore=True,
                min_tokens=2, **kw):
    r"""One name's tokens contain another's: `covMatrix` inside `covMatrix_apply`.

    Scored `|A n B| / min(|A|, |B|)`, which is 1.0 exactly when the smaller
    token set is a subset of the larger. With `require_underscore` (the default)
    the *longer* name must actually be underscore-separated, which is where the
    relation carries meaning -- `Foo.bar` sharing a hump with `Foo.baz` is the
    `keyword` feature's business, not this one.
    """
    M, sets = _token_matrix(names)
    sizes = np.array([len(s) for s in sets], dtype=np.float64)
    underscored = np.array(["_" in str(n).rsplit(".", 1)[-1] for n in names])
    n = len(names)

    inter = (M @ M.T).tocsr()
    rows, cols, vals = [], [], []
    for i in range(n):
        if sizes[i] < min_tokens:
            continue
        lo, hi = inter.indptr[i], inter.indptr[i + 1]
        idx, val = inter.indices[lo:hi], inter.data[lo:hi].astype(np.float64)
        keep = (idx != i) & (sizes[idx] >= min_tokens)
        idx, val = idx[keep], val[keep]
        if len(idx) == 0:
            continue
        score = val / np.maximum(np.minimum(sizes[i], sizes[idx]), 1.0)
        if require_underscore:
            longer = np.where(sizes[idx] >= sizes[i], idx, i)
            score = np.where(underscored[longer], score, 0.0)
        keep = score > 0
        rows.append(np.full(keep.sum(), i)); cols.append(idx[keep]); vals.append(score[keep])
    if not rows:
        return sp.csr_matrix((n, n))
    A = sp.coo_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsr()
    return cap(A, top_m)


def keyword(project, modules, names, top_m=10, idf=True, min_shared=1, **kw):
    """Exact shared name tokens, discounted by how common each token is.

    Without the discount the top neighbours of everything are whatever else says
    `of` or `eq`. `idf=False` gives the raw shared-token count.
    """
    M, sets = _token_matrix(names)
    n = len(names)
    if idf:
        df = np.asarray((M > 0).sum(axis=0)).ravel()
        w = np.log(1.0 + n / np.maximum(df, 1.0)).astype(np.float32)
        W = M @ sp.diags(w)
    else:
        W = M

    raw = (M @ M.T).tocsr()
    A = (W @ M.T).tocsr()
    A = A.multiply(raw >= min_shared)
    return cap(A, top_m)


def proximity(project, modules, names, top_m=10, positions=None, decay=1.0,
              same_module=0.0, **kw):
    """Same module, weighted `1 / (1 + |dpos|)**decay` -- the sequence graph, widened.

    `decay = 1` makes the immediate neighbour weigh 1/2, the next 1/3, and so on,
    so `top_m` naturally keeps the nearest declarations. `same_module` adds a
    flat weight to every within-module pair, for the view that co-location alone
    is the signal; the default leaves it at zero.
    """
    if positions is None:
        raise ValueError("proximity needs the source positions")
    positions = np.asarray(positions, dtype=np.int64)
    n = len(names)
    by_module = {}
    for i in range(n):
        if positions[i] >= 0:
            by_module.setdefault(str(modules[i]), []).append(i)

    rows, cols, vals = [], [], []
    for members in by_module.values():
        members = sorted(members, key=lambda i: positions[i])
        arr = np.array(members)
        pos = positions[arr].astype(np.float64)
        for local, i in enumerate(members):
            # Only the nearest 2 * top_m in source order can survive the cap.
            lo = max(0, local - top_m)
            hi = min(len(members), local + top_m + 1)
            near = arr[lo:hi]
            d = np.abs(pos[lo:hi] - positions[i])
            keep = near != i
            near, d = near[keep], d[keep]
            v = 1.0 / (1.0 + d) ** decay + same_module
            rows.append(np.full(len(near), i)); cols.append(near); vals.append(v)
    if not rows:
        return sp.csr_matrix((n, n))
    A = sp.coo_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsr()
    return cap(A, top_m)


BUILDERS = {"direct": direct, "overlap": overlap, "embedding": embedding,
            "containment": containment, "keyword": keyword, "proximity": proximity}


def build(project, order, weights, top_m=10, verbose=True, **kw):
    """`sum(w_f * scale(F_f))` over the features with nonzero weight.

    Returns `(A, parts)` where `parts` maps a feature name to its scaled,
    unweighted matrix -- so an ablation can reuse them instead of rebuilding.
    """
    modules, names = order["module"], order["name"]
    parts, total = {}, None
    for name in FEATURES:
        w = weights.get(name, 0.0)
        if not w:
            continue
        F = scale(BUILDERS[name](project, modules, names, top_m=top_m,
                                 positions=order["position"], verbose=verbose, **kw))
        parts[name] = F
        if verbose:
            deg = np.asarray((F != 0).sum(axis=1)).ravel()
            print(f"    {name:12} {F.nnz:>8} edges, mean degree {deg.mean():5.1f}, "
                  f"{int((deg == 0).sum())} isolated")
        total = F * w if total is None else total + F * w
    if total is None:
        total = sp.csr_matrix((len(names), len(names)))
    return total.tocsr(), parts
