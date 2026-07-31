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
    in both lists should count once, not twice). For pfr-master, which has no
    proof_dependency_refs at all (see below), combined_refs is therefore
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
}

DEP_FIELDS = ["dependency_refs", "proof_dependency_refs", "combined_refs"]
METRICS = ["raw_count", "jaccard", "overlap", "dice", "cosine"]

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


def load_project_declarations(project_dir):
    """
    Returns dict[(module, name)] -> {
        "dependency_refs": frozenset[(module, name)],
        "proof_dependency_refs": frozenset[(module, name)],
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
        with open(fp, encoding="utf-8") as f:
            doc = json.load(f)
        module = doc["metadata"]["module_name"]
        for command in doc.get("commands", []):
            for decl in command.get("declarations", []):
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
                decls[key] = {
                    "dependency_refs": dep_refs,
                    "proof_dependency_refs": proof_refs,
                    "combined_refs": dep_refs | proof_refs,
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

    result = {"database": db_name, "project_dir": project_dir_name,
              "n_declarations_total": len(decls), "n_declarations_pool": len(keys),
              "n_positive_pairs": len(positive_pairs), "has_proof_dependency_refs": has_proof_refs,
              "combined_equals_dependency_refs_only": not has_proof_refs,
              "variants": {}}
    positive_rows = []

    n = len(keys)
    # Map (i, j) with i<j to a flat position in np.triu_indices(n, k=1)'s
    # ordering: for n items, row i's block starts right after all earlier
    # rows' blocks, each of length (n-1-r). Independent of which dependency
    # field we're looking at, so computed once and reused for both variants.
    row_start = np.zeros(n, dtype=np.int64)
    acc = 0
    for i in range(n):
        row_start[i] = acc
        acc += (n - 1 - i)

    iu, ju = np.triu_indices(n, k=1)

    # Same-module scope: module is the first element of each (module, name)
    # key, i.e. the source file. Compare as integer ids (fast) rather than
    # strings.
    module_names = sorted(set(k[0] for k in keys))
    module_id_of_name = {m: i for i, m in enumerate(module_names)}
    module_id_arr = np.array([module_id_of_name[k[0]] for k in keys], dtype=np.int32)
    same_module_mask = module_id_arr[iu] == module_id_arr[ju]
    print(f"[{db_name}] {int(same_module_mask.sum())} of {iu.shape[0]} pairs "
          f"are within the same module", file=sys.stderr)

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

    for field in DEP_FIELDS:
        if field == "proof_dependency_refs" and not has_proof_refs:
            continue
        print(f"[{db_name}] building {field} matrix ({len(keys)} x vocab)...", file=sys.stderr)
        matrix, sizes = build_matrix(keys, decls, field)
        print(f"[{db_name}] {field}: vocab={matrix.shape[1]}, nnz={matrix.nnz}, "
              f"computing pairwise intersections...", file=sys.stderr)
        inter_sparse = matrix @ matrix.T
        inter_dense = np.asarray(inter_sparse.todense(), dtype=np.float32)
        del inter_sparse

        inter_flat = inter_dense[iu, ju]
        size_i = sizes[iu]
        size_j = sizes[ju]
        del inter_dense

        metrics_flat = pair_metrics(inter_flat, size_i, size_j)

        pos_mask = np.zeros(iu.shape[0], dtype=bool)
        pos_positions = {}
        for (a, b), ia, ib in pos_idx_pairs:
            pos_flat = row_start[ia] + (ib - ia - 1)
            pos_mask[pos_flat] = True
            pos_positions[pos_flat] = (a, b)

        def top_pairs_in_scope(vals, scope_mask):
            top_k = min(TOP_K_EXTREME, int(scope_mask.sum()))
            pairs = []
            if top_k == 0:
                return pairs
            positions = np.where(scope_mask)[0]
            scoped_vals = vals[positions]
            # argpartition for O(n) top-k selection instead of a full sort.
            part = np.argpartition(-scoped_vals, top_k - 1)[:top_k]
            order = part[np.argsort(-scoped_vals[part])]
            for flat_pos in positions[order]:
                # invert flat_pos -> (i, j)
                row = np.searchsorted(row_start, flat_pos, side="right") - 1
                col = flat_pos - row_start[row] + row + 1
                pairs.append({
                    "a": list(keys[row]),
                    "b": list(keys[col]),
                    "value": float(vals[flat_pos]),
                })
            return pairs

        neg_whole_mask = ~pos_mask
        neg_same_module_mask = same_module_mask & ~pos_mask

        variant_result = {}
        for metric in METRICS:
            vals = metrics_flat[metric]
            pos_vals = vals[pos_mask]
            neg_whole_vals = vals[neg_whole_mask]
            neg_same_module_vals = vals[neg_same_module_mask]

            variant_result[metric] = {
                "positive": {"values": pos_vals.tolist(), "stats": summarize(pos_vals)},
                "negative_whole_project": {
                    "stats": summarize(neg_whole_vals),
                    "histogram": histogram(neg_whole_vals, metric),
                },
                "negative_same_module": {
                    "stats": summarize(neg_same_module_vals),
                    "histogram": histogram(neg_same_module_vals, metric),
                },
                "top_negative_pairs_whole_project": top_pairs_in_scope(vals, neg_whole_mask),
                "top_negative_pairs_same_module": top_pairs_in_scope(vals, neg_same_module_mask),
            }
        result["variants"][field] = variant_result

        for flat_pos, (a, b) in pos_positions.items():
            positive_rows.append((field, a, b, {m: float(metrics_flat[m][flat_pos]) for m in METRICS}))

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
    for field in DEP_FIELDS:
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
