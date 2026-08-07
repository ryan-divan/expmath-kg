"""
Dependency-overlap metrics between pairs of Lean declarations.

Motivation: we want to know whether two Lean declarations that formalize the
*same* :NaturalLanguageEntity (via :FORMALIZES, in Neo4j) tend to share more
of their dependencies than two declarations picked at random from the same
project. "Shared dependency" here means: both declarations' `dependency_refs`
(or both declarations' `proof_dependency_refs`, or both declarations'
`combined_refs` -- the deduplicated union of the two) list contains the same
(module, name) target.

Why this reads outputDir/*.json instead of Neo4j's DEPENDS_ON edges: the
light Lean-KG import (src/expmath_kg/lean_kg_light.py) merges dependency_refs
and proof_dependency_refs into a single DEPENDS_ON edge type, and its
postprocess step (cypher/lean/postprocess/light/02_clean_external.cypher)
unconditionally DETACH DELETEs every ExternalDeclaration node that never
resolved to a real LeanDeclaration -- which is *every* mathlib dependency,
since mathlib itself is never loaded as one of these project databases. So
the live graph's DEPENDS_ON edges only ever connect declarations within the
same project; all mathlib (and any other unloaded-project) dependency
information is gone. The raw extractor JSON in lean-projects/*/outputDir/
still has it, keyed by (module, name) on each dependency_refs/
proof_dependency_refs entry, so we compute directly from there.

Neo4j is only used for one thing: finding which pairs of LeanDeclaration
nodes are linked via [:FORMALIZES]->(:NaturalLanguageEntity) to the *same*
entity (the "positive" class). Everything else -- dependency sets, set
sizes, overlap metrics -- comes from the JSON.

JSON is read via ijson (streaming), not json.load, for a specific reason:
some projects (e.g. equational_theories, whose Generated/ subtree holds
computer-generated resolution-proof scripts) have individual outputDir files
into the hundreds of MB to multiple GB -- almost entirely from each
declaration's `proof`/`type_syntax` fields, which this script never reads.
json.load would materialize that entire bulky tree in memory just to reach
the handful of small fields (dependency_refs, proof_dependency_refs,
is_generated, kind, name) actually needed. Streaming one declaration object
at a time bounds peak memory to a single declaration instead of a whole
file, regardless of how large the file is.

Scope decisions (see conversation / README for the fuller rationale):
  - Only projects whose Neo4j database name appears in NEO4J_DATABASES are
    processed (PROJECT_MAP below maps each configured database name to its
    lean-projects/ directory).
  - Declarations with is_generated=true (auto-generated simp lemmas,
    equation lemmas, recursors, ...) are excluded from the pair *pool*
    (neither side of a compared pair is such a declaration), since they are
    never themselves a target of \\lean{...} and would otherwise dilute the
    comparison with implementation artifacts. They remain valid *dependency
    targets* -- if a real theorem depends on one, that still counts as a
    dependency.
  - The "not FORMALIZES-linked" comparison pool is restricted to pairs
    *within the same project* (same Neo4j database), matching the fact that
    FORMALIZES pairs can never cross projects in the first place -- this
    keeps the comparison apples-to-apples instead of diluting it with
    trivially-disjoint cross-topic pairs. Within that, two scopes are
    computed side by side: "whole project" (every non-generated pair in the
    project) and "same module" (restricted further to pairs whose two
    declarations share a `module` -- i.e. the same source file, per the
    (module, name) key), since declarations in the same file may naturally
    share more dependencies just from proximity/being about the same topic,
    and it's worth seeing whether FORMALIZES-same-entity pairs still stand
    out above even that tighter baseline.
  - Dependencies are direct (one-hop) only, not transitively closed --
    transitive closure into mathlib isn't computable here since mathlib's
    own JSON isn't part of this extraction.
  - Given within-project pair counts run into the millions, the full
    negative-class distribution is computed exactly (not sampled) via
    sparse-matrix set intersection (M @ M.T), then summarized as histograms
    + summary statistics rather than retained as raw per-pair rows (which
    would be tens of millions of numbers). The positive class (which is
    small: at most a few hundred pairs per project) is written out in full,
    per-pair, in positive_pairs.csv.
  - `combined_refs` is dependency_refs | proof_dependency_refs per declaration
    (set union, not list concatenation with duplicates -- the metrics below
    are about shared *distinct* dependency identifiers, so a target appearing
    in both lists should count once, not twice). For any project missing
    proof_dependency_refs entirely (see below), combined_refs is therefore
    identical to dependency_refs -- flagged via each project's
    "combined_equals_dependency_refs_only" field in summary.json.

Five metrics are computed for each of the three dependency-set variants
(dependency_refs, proof_dependency_refs, combined_refs), given sets S_A, S_B:
  - raw_count   = |S_A n S_B|
  - jaccard     = |S_A n S_B| / |S_A u S_B|
  - overlap     = |S_A n S_B| / min(|S_A|, |S_B|)   (Szymkiewicz-Simpson)
  - dice        = 2|S_A n S_B| / (|S_A| + |S_B|)
  - cosine      = |S_A n S_B| / sqrt(|S_A| * |S_B|)

Output: dependency_overlap/summary.json (per project, per variant, per
metric: positive-class raw values + summary stats; negative-class histogram
+ summary stats for both the whole-project and same-module scopes; and the
top-20 highest-overlap negative pairs per metric per scope -- candidates
worth a human look, since a non-FORMALIZES pair with unusually high
dependency overlap may be a missed/false-negative FORMALIZES link).
dependency_overlap/positive_pairs.csv: one row per FORMALIZES-same-entity
pair with all 15 metric values (5 metrics x 3 variants).

Read-only against Neo4j (no writes).

Usage: python dependency_overlap_metrics.py [-o dependency_overlap/]
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import sys
from pathlib import Path

import dotenv
import ijson
import numpy as np
from neo4j import GraphDatabase
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[2]

# Maps each NEO4J_DATABASES entry to its lean-projects/ directory. Verified
# by cross-checking a Neo4j LeanDeclaration sample against each project's
# JSON (module, name) pairs.
PROJECT_MAP = {
    "brownian-motion": "brownian-motion-master",
    "ergodic-theory": "lean4-ergodic-theory-main",
    "localic-caratheodory-extensions": "Localic-Caratheodory-Extensions-main",
    "carleson": "carleson-master",
    "pfr": "pfr-master",
    "sphere-eversion": "sphere-eversion-master",
    "flt": "FLT-main",
    "equational-theories": "equational_theories-main",
}

DEP_FIELDS = ["dependency_refs", "proof_dependency_refs", "combined_refs"]
# "_non_mathlib" variants are the same dependency sets with any ref whose
# module starts with "Mathlib." removed -- i.e. project-internal + Lean-core
# (Init./Std./Lean.) dependencies only. Computed alongside the unfiltered
# variants so the artifact can toggle between them without a second pass over
# the JSON.
NON_MATHLIB_DEP_FIELDS = [f"{f}_non_mathlib" for f in DEP_FIELDS]
ALL_DEP_FIELDS = DEP_FIELDS + NON_MATHLIB_DEP_FIELDS
METRICS = ["raw_count", "jaccard", "overlap", "dice", "cosine"]


def _is_mathlib(ref_module):
    return isinstance(ref_module, str) and ref_module.startswith("Mathlib.")

# Same truncation the light-KG import applies to declaration names before
# indexing (src/expmath_kg/lean_kg_light.py: MAX_INDEXED_NAME_LEN), so that
# matching a Neo4j LeanDeclaration.name back to its JSON record still works
# for the handful of pathologically long auto-generated names.
MAX_INDEXED_NAME_LEN = 2000

TOP_K_EXTREME = 20
NUM_HIST_BINS = 60


def get_configured_databases():
    env_path = dotenv.find_dotenv()
    raw = dotenv.get_key(env_path, "NEO4J_DATABASES") or ""
    names = [d.strip() for d in raw.split(",") if d.strip()]
    if not names:
        raise SystemExit("NEO4J_DATABASES is not set in .env (comma-separated list of database names)")
    return names


def _truncate_name(name):
    if isinstance(name, str) and len(name) > MAX_INDEXED_NAME_LEN:
        return name[:MAX_INDEXED_NAME_LEN]
    return name


def _iter_file_declarations(fp):
    """Stream (module_name, declaration_dict) pairs out of one outputDir JSON
    file without ever materializing the whole document. module_name comes
    from `metadata.module_name`, which -- inconveniently -- sits after the
    (potentially huge) `commands` array in these files, so it costs a
    second streaming pass over the same file; both passes are cheap since
    ijson only builds Python objects for the matched sub-path, not whatever
    surrounds it."""
    with open(fp, "rb") as f:
        module = next(ijson.items(f, "metadata.module_name"), None)
    with open(fp, "rb") as f:
        for decl in ijson.items(f, "commands.item.declarations.item"):
            yield module, decl


def load_project_declarations(project_dir):
    """
    Returns (decls, any_proof_refs_key_present) where decls is
    dict[(module, name)] -> {
        "dependency_refs": frozenset[(module, name)],
        "proof_dependency_refs": frozenset[(module, name)],
        "combined_refs": frozenset[(module, name)],
        "is_generated": bool,
        "kind": str,
    }
    Later files overwrite earlier ones only on an actual key collision (which
    would indicate a duplicate declaration name within one module -- logged,
    not expected).
    """
    files = glob.glob(str(project_dir / "outputDir" / "**" / "*.json"), recursive=True)
    decls = {}
    collisions = 0
    any_proof_refs_key_present = False
    for fp in files:
        for module, decl in _iter_file_declarations(fp):
            key = (module, decl["name"])
            if key in decls:
                collisions += 1
                continue
            if "proof_dependency_refs" in decl:
                any_proof_refs_key_present = True
            dep_refs = frozenset(
                (r.get("module") or module, r["name"])
                for r in decl.get("dependency_refs", [])
                if r.get("name")
            )
            proof_refs = frozenset(
                (r.get("module") or module, r["name"])
                for r in decl.get("proof_dependency_refs", [])
                if r.get("name")
            )
            combined_refs = dep_refs | proof_refs
            dep_refs_nm = frozenset(r for r in dep_refs if not _is_mathlib(r[0]))
            proof_refs_nm = frozenset(r for r in proof_refs if not _is_mathlib(r[0]))
            decls[key] = {
                "dependency_refs": dep_refs,
                "proof_dependency_refs": proof_refs,
                "combined_refs": combined_refs,
                "dependency_refs_non_mathlib": dep_refs_nm,
                "proof_dependency_refs_non_mathlib": proof_refs_nm,
                "combined_refs_non_mathlib": dep_refs_nm | proof_refs_nm,
                "is_generated": bool(decl.get("is_generated", False)),
                "kind": decl.get("kind"),
            }
    if collisions:
        print(f"  warning: {collisions} duplicate (module, name) keys ignored", file=sys.stderr)
    return decls, any_proof_refs_key_present


def fetch_formalizes_groups(session):
    """
    Returns a list of groups; each group is a list of (module, name) tuples
    for LeanDeclarations that :FORMALIZES the same :NaturalLanguageEntity.
    Only groups of size >= 2 produce pairs.
    """
    rows = session.run(
        "MATCH (e:NaturalLanguageEntity)<-[:FORMALIZES]-(d:LeanDeclaration) "
        "WITH e, collect(DISTINCT {module: d.module, name: d.name}) AS decls "
        "WHERE size(decls) >= 2 "
        "RETURN decls"
    ).data()
    return [[(d["module"], d["name"]) for d in row["decls"]] for row in rows]


def resolve_key(key, decls):
    """Look up a (module, name) key from Neo4j against the JSON-derived decl
    table, falling back to the same name-truncation the importer applies."""
    if key in decls:
        return key
    truncated = (key[0], _truncate_name(key[1]))
    if truncated in decls:
        return truncated
    return None


def build_matrix(keys, decls, field):
    """keys: ordered list of (module, name) declaration keys to include as
    rows. Returns (csr boolean-valued float32 matrix, row sizes array)."""
    vocab = {}
    rows, cols = [], []
    for i, key in enumerate(keys):
        for dep in decls[key][field]:
            col = vocab.setdefault(dep, len(vocab))
            rows.append(i)
            cols.append(col)
    data = np.ones(len(rows), dtype=np.float32)
    matrix = sparse.csr_matrix((data, (rows, cols)), shape=(len(keys), len(vocab)), dtype=np.float32)
    sizes = np.asarray(matrix.sum(axis=1)).ravel()
    return matrix, sizes


def pair_metrics(inter, size_i, size_j):
    """Vectorized metrics from intersection counts + row/col set sizes."""
    union = size_i + size_j - inter
    min_size = np.minimum(size_i, size_j)
    denom_cos = np.sqrt(size_i * size_j)
    with np.errstate(divide="ignore", invalid="ignore"):
        jaccard = np.where(union > 0, inter / union, 0.0)
        overlap = np.where(min_size > 0, inter / min_size, 0.0)
        dice = np.where((size_i + size_j) > 0, 2 * inter / (size_i + size_j), 0.0)
        cosine = np.where(denom_cos > 0, inter / denom_cos, 0.0)
    return {
        "raw_count": inter,
        "jaccard": jaccard,
        "overlap": overlap,
        "dice": dice,
        "cosine": cosine,
    }


def summarize(values):
    if len(values) == 0:
        return None
    values = np.asarray(values, dtype=np.float64)
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "p5": float(np.percentile(values, 5)),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def histogram(values, metric):
    values = np.asarray(values, dtype=np.float64)
    if metric == "raw_count":
        hi = max(1.0, float(values.max())) if values.size else 1.0
        edges = np.linspace(0, hi, NUM_HIST_BINS + 1)
    else:
        edges = np.linspace(0.0, 1.0, NUM_HIST_BINS + 1)
    counts, _ = np.histogram(values, bins=edges)
    return {"bin_edges": edges.tolist(), "counts": counts.tolist()}


# A project whose non-generated pool exceeds this many declarations has too
# many possible pairs (n*(n-1)/2) for the exact dense-matrix approach below
# to fit in memory -- e.g. equational_theories' ~47.5k declarations means
# ~1.13 BILLION pairs, and even just np.triu_indices for that many pairs is
# multiple GB of int64 arrays before any actual computation starts. Above
# this threshold, the "whole project" negative scope falls back to a large
# random sample (see sample_whole_project_pairs) instead of the exact
# population; the "same module" scope stays exact regardless of project
# size (see exact_same_module_pairs), since module sizes (tens to a few
# hundred declarations per source file) never approach this problem.
SAMPLE_THRESHOLD_DECLARATIONS = 10_000
WHOLE_PROJECT_SAMPLE_SIZE = 20_000_000
SAMPLE_CHUNK_SIZE = 2_000_000
SAMPLE_SEED = 0


def make_positive_exclude_mask(lo, hi, pos_idx_pairs):
    """lo, hi: int arrays of row indices with lo[k] < hi[k]. Returns a
    boolean mask, True where (lo[k], hi[k]) is a declared FORMALIZES-pair --
    pos_idx_pairs is always small (at most a few hundred), so a handful of
    vectorized comparisons is cheap even against multi-million-length lo/hi."""
    mask = np.zeros(lo.shape, dtype=bool)
    for _, ia, ib in pos_idx_pairs:
        pa, pb = (ia, ib) if ia < ib else (ib, ia)
        mask |= (lo == pa) & (hi == pb)
    return mask


def top_pairs_from_indices(vals, lo, hi, keys, top_k_limit):
    top_k = min(top_k_limit, vals.size)
    if top_k == 0:
        return []
    part = np.argpartition(-vals, top_k - 1)[:top_k]
    order = part[np.argsort(-vals[part])]
    return [
        {"a": list(keys[lo[idx]]), "b": list(keys[hi[idx]]), "value": float(vals[idx])}
        for idx in order
    ]


def sample_whole_project_pairs(matrix, sizes, n, pos_idx_pairs, sample_size, chunk_size, seed):
    """Uniformly sample (i, j) pairs with i < j from n items too numerous to
    enumerate exactly, excluding declared FORMALIZES positives, and return
    per-metric value arrays plus the sampled (lo, hi) row indices. Computes
    each chunk's intersection counts via sparse row-gather + elementwise
    multiply (the same operation matrix @ matrix.T performs for every pair
    at once in the exact path) restricted to just the sampled row pairs, so
    memory stays bounded by chunk_size regardless of n."""
    rng = np.random.default_rng(seed)
    collected = {m: [] for m in METRICS}
    collected_lo, collected_hi = [], []
    total = 0
    attempts = 0
    max_attempts = sample_size * 4 + 10_000_000
    while total < sample_size and attempts < max_attempts:
        batch = min(chunk_size, sample_size - total)
        ii = rng.integers(0, n, size=batch, dtype=np.int64)
        jj = rng.integers(0, n, size=batch, dtype=np.int64)
        attempts += batch
        keep = ii != jj
        ii, jj = ii[keep], jj[keep]
        lo = np.minimum(ii, jj)
        hi = np.maximum(ii, jj)
        if pos_idx_pairs:
            keep = ~make_positive_exclude_mask(lo, hi, pos_idx_pairs)
            lo, hi = lo[keep], hi[keep]
        if lo.size == 0:
            continue
        inter = np.asarray(matrix[lo].multiply(matrix[hi]).sum(axis=1)).ravel().astype(np.float32)
        size_i = sizes[lo]
        size_j = sizes[hi]
        m = pair_metrics(inter, size_i, size_j)
        for metric in METRICS:
            collected[metric].append(m[metric])
        collected_lo.append(lo)
        collected_hi.append(hi)
        total += lo.size

    metrics_out = {
        metric: (np.concatenate(collected[metric]) if collected[metric] else np.zeros(0, dtype=np.float32))
        for metric in METRICS
    }
    lo_out = np.concatenate(collected_lo) if collected_lo else np.zeros(0, dtype=np.int64)
    hi_out = np.concatenate(collected_hi) if collected_hi else np.zeros(0, dtype=np.int64)
    return metrics_out, lo_out, hi_out, total


def exact_same_module_pairs(matrix, sizes, module_id_arr, pos_idx_pairs):
    """Exact same-module pair metrics via small per-module dense blocks.
    Module sizes are tens to a few hundred declarations even in huge
    projects (a module is one source file), so this never needs an O(n^2)
    structure regardless of overall project size -- unlike the whole-project
    scope, this stays exact everywhere."""
    groups = {}
    for idx, mod_id in enumerate(module_id_arr):
        groups.setdefault(int(mod_id), []).append(idx)

    all_metrics = {m: [] for m in METRICS}
    all_lo, all_hi = [], []
    for indices in groups.values():
        k = len(indices)
        if k < 2:
            continue
        idx_arr = np.array(indices, dtype=np.int64)
        sub = matrix[idx_arr]
        inter_sub = np.asarray((sub @ sub.T).todense(), dtype=np.float32)
        iu, ju = np.triu_indices(k, k=1)
        inter_flat = inter_sub[iu, ju]
        lo = idx_arr[iu]
        hi = idx_arr[ju]
        size_i = sizes[lo]
        size_j = sizes[hi]
        m = pair_metrics(inter_flat, size_i, size_j)
        for metric in METRICS:
            all_metrics[metric].append(m[metric])
        all_lo.append(lo)
        all_hi.append(hi)

    metrics_out = {
        metric: (np.concatenate(all_metrics[metric]) if all_metrics[metric] else np.zeros(0, dtype=np.float32))
        for metric in METRICS
    }
    lo_out = np.concatenate(all_lo) if all_lo else np.zeros(0, dtype=np.int64)
    hi_out = np.concatenate(all_hi) if all_hi else np.zeros(0, dtype=np.int64)

    if pos_idx_pairs and lo_out.size:
        keep = ~make_positive_exclude_mask(lo_out, hi_out, pos_idx_pairs)
        metrics_out = {metric: vals[keep] for metric, vals in metrics_out.items()}
        lo_out, hi_out = lo_out[keep], hi_out[keep]

    return metrics_out, lo_out, hi_out


def positive_pair_metrics_direct(decls, field, resolved_positive_pairs):
    """Positive-pair metrics computed directly from declaration dependency
    sets -- no N x N structure needed at all, so this works the same way
    regardless of whether the project uses the exact or sampled whole-project
    path. Returns (a, b, {metric: value}) tuples."""
    if not resolved_positive_pairs:
        return []
    inter, size_a, size_b = [], [], []
    for a, b in resolved_positive_pairs:
        A, B = decls[a][field], decls[b][field]
        inter.append(len(A & B))
        size_a.append(len(A))
        size_b.append(len(B))
    m = pair_metrics(np.array(inter, dtype=np.float32),
                      np.array(size_a, dtype=np.float32),
                      np.array(size_b, dtype=np.float32))
    return [
        (a, b, {metric: float(m[metric][i]) for metric in METRICS})
        for i, (a, b) in enumerate(resolved_positive_pairs)
    ]


def process_project(db_name, project_dir_name, session):
    print(f"[{db_name}] loading declarations from JSON...", file=sys.stderr)
    decls, has_proof_refs = load_project_declarations(REPO_ROOT / "lean-projects" / project_dir_name)
    print(f"[{db_name}] {len(decls)} declarations parsed", file=sys.stderr)
    if not has_proof_refs:
        print(f"[{db_name}] NOTE: no declaration in this project's JSON has a "
              f"proof_dependency_refs field at all (extractor did not emit it for "
              f"this project) -- skipping the proof_dependency_refs variant for "
              f"{db_name} rather than reporting misleading all-zero metrics. "
              f"combined_refs will still be computed but is identical to "
              f"dependency_refs for {db_name} as a result.",
              file=sys.stderr)

    keys = sorted(k for k, v in decls.items() if not v["is_generated"])
    index_of = {k: i for i, k in enumerate(keys)}
    print(f"[{db_name}] {len(keys)} non-generated declarations in comparison pool", file=sys.stderr)

    print(f"[{db_name}] fetching FORMALIZES-same-entity groups...", file=sys.stderr)
    groups = fetch_formalizes_groups(session)
    positive_pairs = set()
    unresolved = 0
    for group in groups:
        resolved = []
        for key in group:
            rk = resolve_key(key, decls)
            if rk is None:
                unresolved += 1
                continue
            resolved.append(rk)
        for a, b in itertools.combinations(sorted(set(resolved)), 2):
            positive_pairs.add((a, b))
    if unresolved:
        print(f"[{db_name}] warning: {unresolved} FORMALIZES declaration refs "
              f"did not resolve to any JSON declaration", file=sys.stderr)
    print(f"[{db_name}] {len(positive_pairs)} positive (FORMALIZES-same-entity) pairs", file=sys.stderr)

    n = len(keys)
    large_mode = n > SAMPLE_THRESHOLD_DECLARATIONS
    if large_mode:
        print(f"[{db_name}] {n} declarations exceeds the exact-computation threshold "
              f"({SAMPLE_THRESHOLD_DECLARATIONS}) -- whole-project negative scope will be "
              f"sampled ({WHOLE_PROJECT_SAMPLE_SIZE:,} pairs) instead of computed exactly; "
              f"same-module scope stays exact regardless.", file=sys.stderr)

    result = {"database": db_name, "project_dir": project_dir_name,
              "n_declarations_total": len(decls), "n_declarations_pool": len(keys),
              "n_positive_pairs": len(positive_pairs), "has_proof_dependency_refs": has_proof_refs,
              "combined_equals_dependency_refs_only": not has_proof_refs,
              "whole_project_scope_sampled": large_mode,
              "variants": {}}
    positive_rows = []

    # Same-module scope: module is the first element of each (module, name)
    # key, i.e. the source file. Compare as integer ids (fast) rather than
    # strings.
    module_names = sorted(set(k[0] for k in keys))
    module_id_of_name = {m: i for i, m in enumerate(module_names)}
    module_id_arr = np.array([module_id_of_name[k[0]] for k in keys], dtype=np.int32)

    pos_idx_pairs = []
    generated_side_drops = 0
    for a, b in positive_pairs:
        if a in index_of and b in index_of:
            ia, ib = index_of[a], index_of[b]
            if ia > ib:
                ia, ib = ib, ia
            pos_idx_pairs.append(((a, b), ia, ib))
        else:
            generated_side_drops += 1
    if generated_side_drops:
        print(f"[{db_name}] warning: {generated_side_drops} positive pairs excluded from "
              f"per-pair metrics because one side is an is_generated declaration", file=sys.stderr)
    resolved_positive_pairs = [pair for pair, _, _ in pos_idx_pairs]

    if not large_mode:
        # Map (i, j) with i<j to a flat position in np.triu_indices(n, k=1)'s
        # ordering: for n items, row i's block starts right after all earlier
        # rows' blocks, each of length (n-1-r).
        row_start = np.zeros(n, dtype=np.int64)
        acc = 0
        for i in range(n):
            row_start[i] = acc
            acc += (n - 1 - i)

        iu, ju = np.triu_indices(n, k=1)
        same_module_mask = module_id_arr[iu] == module_id_arr[ju]
        print(f"[{db_name}] {int(same_module_mask.sum())} of {iu.shape[0]} pairs "
              f"are within the same module", file=sys.stderr)

    for field in ALL_DEP_FIELDS:
        if field.startswith("proof_dependency_refs") and not has_proof_refs:
            continue
        print(f"[{db_name}] building {field} matrix ({len(keys)} x vocab)...", file=sys.stderr)
        matrix, sizes = build_matrix(keys, decls, field)
        print(f"[{db_name}] {field}: vocab={matrix.shape[1]}, nnz={matrix.nnz}, "
              f"computing pairwise intersections...", file=sys.stderr)

        pos_rows_this_field = positive_pair_metrics_direct(decls, field, resolved_positive_pairs)
        pos_metric_arrays = {
            metric: np.array([row[2][metric] for row in pos_rows_this_field], dtype=np.float32)
            for metric in METRICS
        }

        if large_mode:
            whole_metrics, whole_lo, whole_hi, whole_total = sample_whole_project_pairs(
                matrix, sizes, n, pos_idx_pairs, WHOLE_PROJECT_SAMPLE_SIZE, SAMPLE_CHUNK_SIZE, SAMPLE_SEED)
            print(f"[{db_name}] {field}: sampled {whole_total:,} whole-project pairs", file=sys.stderr)
            same_mod_metrics, same_mod_lo, same_mod_hi = exact_same_module_pairs(
                matrix, sizes, module_id_arr, pos_idx_pairs)
            print(f"[{db_name}] {field}: {same_mod_lo.size:,} exact same-module pairs", file=sys.stderr)

            variant_result = {}
            for metric in METRICS:
                variant_result[metric] = {
                    "positive": {"values": pos_metric_arrays[metric].tolist(), "stats": summarize(pos_metric_arrays[metric])},
                    "negative_whole_project": {
                        "stats": summarize(whole_metrics[metric]),
                        "histogram": histogram(whole_metrics[metric], metric),
                        "sampled": True,
                        "sample_size": int(whole_total),
                    },
                    "negative_same_module": {
                        "stats": summarize(same_mod_metrics[metric]),
                        "histogram": histogram(same_mod_metrics[metric], metric),
                        "sampled": False,
                    },
                    "top_negative_pairs_whole_project": top_pairs_from_indices(
                        whole_metrics[metric], whole_lo, whole_hi, keys, TOP_K_EXTREME),
                    "top_negative_pairs_same_module": top_pairs_from_indices(
                        same_mod_metrics[metric], same_mod_lo, same_mod_hi, keys, TOP_K_EXTREME),
                }
            result["variants"][field] = variant_result
        else:
            inter_sparse = matrix @ matrix.T
            inter_dense = np.asarray(inter_sparse.todense(), dtype=np.float32)
            del inter_sparse

            inter_flat = inter_dense[iu, ju]
            size_i = sizes[iu]
            size_j = sizes[ju]
            del inter_dense

            metrics_flat = pair_metrics(inter_flat, size_i, size_j)

            pos_mask = np.zeros(iu.shape[0], dtype=bool)
            for _, ia, ib in pos_idx_pairs:
                pos_mask[row_start[ia] + (ib - ia - 1)] = True

            neg_whole_mask = ~pos_mask
            neg_same_module_mask = same_module_mask & ~pos_mask

            variant_result = {}
            for metric in METRICS:
                vals = metrics_flat[metric]
                neg_whole_vals = vals[neg_whole_mask]
                neg_same_module_vals = vals[neg_same_module_mask]

                variant_result[metric] = {
                    "positive": {"values": pos_metric_arrays[metric].tolist(), "stats": summarize(pos_metric_arrays[metric])},
                    "negative_whole_project": {
                        "stats": summarize(neg_whole_vals),
                        "histogram": histogram(neg_whole_vals, metric),
                        "sampled": False,
                    },
                    "negative_same_module": {
                        "stats": summarize(neg_same_module_vals),
                        "histogram": histogram(neg_same_module_vals, metric),
                        "sampled": False,
                    },
                    "top_negative_pairs_whole_project": top_pairs_from_indices(
                        vals[neg_whole_mask], iu[neg_whole_mask], ju[neg_whole_mask], keys, TOP_K_EXTREME),
                    "top_negative_pairs_same_module": top_pairs_from_indices(
                        vals[neg_same_module_mask], iu[neg_same_module_mask], ju[neg_same_module_mask], keys, TOP_K_EXTREME),
                }
            result["variants"][field] = variant_result

        for a, b, mvals in pos_rows_this_field:
            positive_rows.append((field, a, b, mvals))

    # Reshape positive_rows (per-field) into one row per pair with columns for both fields.
    by_pair = {}
    for field, a, b, mvals in positive_rows:
        pair_key = (a, b)
        row = by_pair.setdefault(pair_key, {"database": db_name, "a_module": a[0], "a_name": a[1],
                                             "b_module": b[0], "b_name": b[1]})
        for m in METRICS:
            row[f"{field}__{m}"] = mvals[m]
    return result, list(by_pair.values())


def write_positive_pairs_csv(all_positive_rows, out_path):
    import csv
    columns = ["database", "a_module", "a_name", "b_module", "b_name"]
    for field in ALL_DEP_FIELDS:
        for m in METRICS:
            columns.append(f"{field}__{m}")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in all_positive_rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output-dir", default=str(REPO_ROOT / "dependency_overlap"),
                         help="Directory to write summary.json and positive_pairs.csv into")
    parser.add_argument("--only", nargs="+", default=None,
                         help="Restrict to these NEO4J_DATABASES entries (for quick testing)")
    args = parser.parse_args()

    dotenv.load_dotenv(REPO_ROOT / ".env")
    configured = get_configured_databases()
    if args.only:
        configured = [db for db in configured if db in args.only]
    databases = [db for db in configured if db in PROJECT_MAP]
    skipped = [db for db in configured if db not in PROJECT_MAP]
    if skipped:
        print(f"NEO4J_DATABASES entries with no known lean-projects/ mapping, skipped: {skipped}", file=sys.stderr)

    uri = os.environ["NEO4J_URI"]
    user = os.environ["NEO4J_USER"]
    password = os.environ["NEO4J_PASSWORD"]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    all_positive_rows = []
    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        for db_name in databases:
            with driver.session(database=db_name) as session:
                result, positive_rows = process_project(db_name, PROJECT_MAP[db_name], session)
                all_results.append(result)
                all_positive_rows.extend(positive_rows)
    finally:
        driver.close()

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"projects": all_results}, f, indent=2)

    csv_path = out_dir / "positive_pairs.csv"
    write_positive_pairs_csv(all_positive_rows, csv_path)

    print(f"Wrote {summary_path}", file=sys.stderr)
    print(f"Wrote {csv_path} ({len(all_positive_rows)} rows)", file=sys.stderr)


if __name__ == "__main__":
    main()
