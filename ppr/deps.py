r"""Shared-dependency edges: what two declarations are both built out of.

The sequence graph (:mod:`ppr.graph`) says two declarations were *written*
together. This says they were *proved* out of the same material -- if two
declarations both invoke `MeasureTheory.integral_add` and eleven other lemmas,
they are doing similar work whatever their names look like. The more references
they share, the heavier the edge and so the higher the transition probability
between them.

## Where the dependencies come from

`projects/<dir>/kg/**/*.json`, not Neo4j. The light Lean-KG import merges
`dependency_refs` and `proof_dependency_refs` into one `DEPENDS_ON` type and
truncates, so the graph's copy cannot answer "statement premises or proof
premises?" and is lossy besides. The project JSON still carries both fields,
each entry a `{module, name}` pair, and that is what is read here --
`scripts/lean/dependency_overlap_metrics.py` reads them for the same reason.

Files are streamed with `ijson`: a declaration record carries `typeFull`,
`source` and the whole `proof_dependencies` tree, and `json.load` would
materialise all of it to reach two small lists.

## Turning overlaps into edges

Membership becomes a sparse binary matrix `M` (declarations x distinct
references), and `M M^T` is every pair's shared-reference count in one sparse
product. Two things keep that from being a dense disaster, and both are about
the graph rather than about the answer key:

* `min_shared` (default 2) -- one shared reference is not evidence. Nearly every
  declaration in a project cites `Eq` or `Nat`, so a threshold of 1 connects
  the project to itself.
* `top_m` (default 10) -- keep only each declaration's strongest neighbours.
  Without a cap, a handful of hub declarations that cite hundreds of lemmas
  acquire thousands of edges and the walk drains into them.

`weight="count"` (default) is the raw shared count, as asked: more shared
dependencies, more transition probability. `weight="idf"` discounts a reference
by how many declarations use it, so sharing `Nat.succ` counts for less than
sharing something rare; `weight="jaccard"` normalises by union size. Both are
available and neither is the default, because the default should be the thing
that was actually specified.

## Scale against the sequence edges

A raw shared count runs to 60 or more while a sequence edge weighs 1, so mixing
them naively deletes the sequence graph. `dependency_graph` therefore divides
the counts by their median, making a *typical* shared-dependency edge weigh
about the same as a sequence edge, and `dep_weight` scales the whole family from
there. The median is a property of the graph, not of the labels.
"""

import glob
import os
import sys

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROJECTS_DIR = os.path.join(ROOT, "projects")
CACHE_DIR = os.path.join(HERE, "cache")

#: The light import truncates names before indexing
#: (`src/expmath_kg/lean_kg_light.py`), so a Neo4j name can be a prefix of the
#: JSON one. Same constant, so the handful of pathological auto-generated names
#: still match.
MAX_INDEXED_NAME_LEN = 2000

FIELDS = ("dependency_refs", "proof_dependency_refs", "combined")


def resolve_project_dir(modules, projects_dir=PROJECTS_DIR):
    """Find the `projects/` directory whose modules match this project's.

    Matched rather than looked up in a table: the directories carry version
    suffixes that change (`FLT-main` became `FLT-4.32.0`), and a stale hardcoded
    map fails silently by finding nothing to overlap.

    Matching is on file paths, which is cheap, and a kg tree drops the module's
    leading package component -- `ErgodicTheory.Cocycle.Basic` is stored at
    `kg/Cocycle/Basic.json` -- so both forms count as a hit. The authoritative
    module name still comes from each file's `metadata.module_name` when the
    references are actually read.
    """
    want = {str(m) for m in modules}
    stripped = {m.split(".", 1)[1] for m in want if "." in m}
    best, best_hit = None, 0
    for path in sorted(glob.glob(os.path.join(projects_dir, "*", "kg"))):
        seen = set()
        for fp in glob.glob(os.path.join(path, "**", "*.json"), recursive=True):
            rel = os.path.relpath(fp, path)
            seen.add(os.path.splitext(rel)[0].replace(os.sep, "."))
        hit = len(want & seen) + len(stripped & seen)
        if hit > best_hit:
            best, best_hit = os.path.dirname(path), hit
    if best is None:
        raise FileNotFoundError(
            f"no directory under {projects_dir} has a kg/ tree matching these "
            f"{len(want)} modules (looked for e.g. {sorted(want)[:3]})")
    return best, best_hit / max(len(want), 1)


def _iter_declarations(path):
    """Stream `(module, declaration)` out of one kg JSON without loading it.

    `metadata.module_name` sits after the `commands` array, so reaching it costs
    a second pass; both are cheap because ijson only builds objects for the
    matched sub-path.
    """
    try:
        import ijson
    except ImportError:
        sys.exit("this module needs ijson (pip install ijson)")
    with open(path, "rb") as handle:
        module = next(ijson.items(handle, "metadata.module_name"), None)
    with open(path, "rb") as handle:
        for decl in ijson.items(handle, "commands.item.declarations.item"):
            yield module, decl


def load_reference_sets(project_dir, field="combined"):
    """`(module, name) -> frozenset` of referenced `(module, name)` pairs."""
    if field not in FIELDS:
        raise ValueError(f"field must be one of {FIELDS}, not {field!r}")
    out = {}
    files = glob.glob(os.path.join(project_dir, "kg", "**", "*.json"), recursive=True)
    if not files:
        raise FileNotFoundError(f"no kg JSON under {project_dir}")
    for path in files:
        for module, decl in _iter_declarations(path):
            name = decl.get("name")
            if not name:
                continue
            key = (module, name[:MAX_INDEXED_NAME_LEN])
            if key in out:                      # duplicate name in one module
                continue
            refs = set()
            wanted = (("dependency_refs", "proof_dependency_refs")
                      if field == "combined" else (field,))
            for which in wanted:
                for r in decl.get(which) or []:
                    if r.get("name"):
                        refs.add((r.get("module") or module, r["name"]))
            out[key] = frozenset(refs)
    return out


def incidence(project, modules, names, field="combined", cache_dir=CACHE_DIR,
              projects_dir=PROJECTS_DIR, refresh=False, verbose=True):
    """Sparse binary `(columns x distinct references)` membership matrix.

    Rows are the matrix columns of `export/<project>.npz`, in their order.
    Cached under `ppr/cache/`; the reference vocabulary is not cached, only
    membership, since nothing downstream needs the names back.
    """
    path = os.path.join(cache_dir, f"{project}.deps.{field}.npz")
    if os.path.exists(path) and not refresh:
        return sp.load_npz(path)

    project_dir, coverage = resolve_project_dir(modules, projects_dir)
    refs = load_reference_sets(project_dir, field=field)

    vocab, rows, cols = {}, [], []
    matched = 0
    for i, (m, n) in enumerate(zip(modules, names)):
        got = refs.get((str(m), str(n)[:MAX_INDEXED_NAME_LEN]))
        if got is None:
            continue
        matched += 1
        for r in got:
            j = vocab.setdefault(r, len(vocab))
            rows.append(i)
            cols.append(j)
    if verbose:
        print(f"    dependencies: {os.path.basename(project_dir)} "
              f"({coverage:.2f} module coverage), {matched}/{len(names)} "
              f"declarations matched, {len(vocab)} distinct references")
    if not matched:
        raise ValueError(
            f"{project}: no declaration in {project_dir} matched a matrix "
            f"column by (module, name); the export and the checkout disagree")

    M = sp.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                      shape=(len(names), max(len(vocab), 1)), dtype=np.float32).tocsr()
    os.makedirs(cache_dir, exist_ok=True)
    sp.save_npz(path, M)
    return M


def shared_counts(M, min_shared=2, top_m=10, weight="count", chunk=2048):
    """Symmetric sparse matrix of shared-reference weight between declarations.

    `M M^T` in row chunks, thresholded at `min_shared` and capped at `top_m`
    neighbours per row before anything is materialised -- the full product is
    dense enough on a real project to be unusable, since every declaration
    shares `Eq` with every other.

    Symmetrised with `maximum` after the cap: an edge kept from either endpoint
    survives, so a declaration is never silently cut off from a neighbour that
    ranked it highly.
    """
    if weight not in ("count", "idf", "jaccard"):
        raise ValueError(f"weight must be count, idf or jaccard, not {weight!r}")
    n = M.shape[0]
    sizes = np.asarray(M.sum(axis=1)).ravel()

    W = M
    if weight == "idf":
        df = np.asarray((M > 0).sum(axis=0)).ravel()
        idf = np.log(1.0 + n / np.maximum(df, 1.0)).astype(np.float32)
        W = M @ sp.diags(idf.astype(np.float32))

    rows, cols, vals = [], [], []
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        block = (W[start:stop] @ M.T).tocsr()   # weighted overlap, counts if weight=count
        raw = (M[start:stop] @ M.T).tocsr() if weight != "count" else block
        for local in range(stop - start):
            i = start + local
            lo, hi = block.indptr[local], block.indptr[local + 1]
            idx = block.indices[lo:hi]
            val = block.data[lo:hi].astype(np.float64)
            counts = raw.data[raw.indptr[local]:raw.indptr[local + 1]]
            keep = (idx != i) & (counts >= min_shared)
            idx, val = idx[keep], val[keep]
            if weight == "jaccard":
                union = sizes[i] + sizes[idx] - counts[keep]
                val = val / np.maximum(union, 1.0)
            if len(idx) > top_m:
                pick = np.argpartition(-val, top_m - 1)[:top_m]
                idx, val = idx[pick], val[pick]
            rows.append(np.full(len(idx), i)); cols.append(idx); vals.append(val)

    if not rows:
        return sp.csr_matrix((n, n))
    A = sp.coo_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsr()
    return A.maximum(A.T)


def dependency_graph(project, modules, names, field="combined", min_shared=2,
                     top_m=10, weight="count", dep_weight=1.0, cache_dir=CACHE_DIR,
                     projects_dir=PROJECTS_DIR, verbose=True):
    """The shared-dependency adjacency, scaled to sit beside the sequence graph.

    Weights are divided by their median so that a typical shared-dependency edge
    weighs about 1 -- what a sequence edge weighs -- and then multiplied by
    `dep_weight`. Without that, raw counts reaching 60 against a sequence edge
    of 1 would leave the source-order structure with no probability at all.
    """
    if dep_weight == 0:
        return sp.csr_matrix((len(names), len(names)))
    M = incidence(project, modules, names, field=field, cache_dir=cache_dir,
                  projects_dir=projects_dir, verbose=verbose)
    A = shared_counts(M, min_shared=min_shared, top_m=top_m, weight=weight)
    if A.nnz:
        median = float(np.median(A.data))
        A = A * (dep_weight / max(median, 1e-12))
    return A.tocsr()
