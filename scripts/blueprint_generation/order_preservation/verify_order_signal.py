"""
Verifies (does not yet build a feature for) the hypothesis: true FORMALIZES
matches tend to preserve relative order -- i.e. among declarations within the
same Lean module, their order in the file tends to agree with the document
order of the NL environments they formalize. Purely empirical check against
ground truth before deciding how (or whether) to operationalize this as a
feature -- per user direction, not building anything downstream yet.

Data sources (read-only Neo4j, no writes):
  - Lean declaration order-within-module: LeanDeclaration.local_id, e.g.
    "decl-000030" -- confirmed to be a zero-padded per-module sequence
    (matches the outputDir JSON's decl-NNNNNN scheme); the trailing integer
    is used directly as the intra-module order key.
  - NL document order: NaturalLanguageEntity.start, a [line, col] pair
    (confirmed against real data: line numbers increase monotonically
    through print.tex) -- start[0] used as the document-order key. Only
    kind="environment" nodes are queried (matches the "claim-like" subset
    already used by build_nl_lean_similarity_matrix.py).
  - True pairs: each project's npz `truth` array (nl_id -> lean_name), same
    ground truth used throughout this session.

Method: for every Lean module that has >=2 true-match pairs, take the list of
(lean_order, nl_line) pairs for that module and count concordant vs
discordant pairs (a pair of pairs (p, q) is concordant if lean_order and
nl_line agree in relative order, i.e. sign(lean_order_p - lean_order_q) ==
sign(nl_line_p - nl_line_q); ties on either side excluded). Pooled across all
modules and all six projects: concordance_rate = concordant / (concordant +
discordant). 0.5 = no relationship (random order), 1.0 = perfectly
order-preserving, 0.0 = perfectly order-REVERSING. Reported both pooled and
per-project, plus a per-module Kendall-tau distribution so a few
huge/atypical modules can't alone drive the pooled number.

Usage: python verify_order_signal.py
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import os
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import dotenv
import numpy as np
from neo4j import GraphDatabase
from scipy.stats import kendalltau

REPO_ROOT = Path(__file__).resolve().parents[3]
SIMILARITY_DIR = REPO_ROOT / "Google Drive Download" / "Finalized Datasets" / "similarity matrices"
PROJECTS = ["brownian-motion", "carleson", "ergodic-theory", "flt", "pfr", "sphere-eversion"]


def fetch_nl_lines(session):
    rows = session.run(
        'MATCH (n:NaturalLanguageEntity) WHERE n.kind = "environment" '
        'RETURN n.id AS id, n.start AS start'
    )
    nl_line = {}
    for r in rows:
        start = r["start"]
        line = int(start.strip("[]").split(",")[0]) if isinstance(start, str) else int(start[0])
        nl_line[r["id"]] = line
    return nl_line


def fetch_lean_order(session):
    rows = session.run(
        'MATCH (d:LeanDeclaration) RETURN d.module AS module, d.name AS name, d.local_id AS local_id'
    )
    order = {}
    for r in rows:
        local_id = r["local_id"]
        if not local_id or "-" not in local_id:
            continue
        try:
            seq = int(local_id.rsplit("-", 1)[1])
        except ValueError:
            continue
        order[(r["module"], r["name"])] = seq
    return order


def concordance(pairs):
    """pairs: list of (lean_order, nl_line). Returns (concordant, discordant)
    counts over all C(n,2) combinations, ties excluded."""
    conc = disc = 0
    for (lo1, nl1), (lo2, nl2) in combinations(pairs, 2):
        if lo1 == lo2 or nl1 == nl2:
            continue
        agree = (lo1 - lo2) * (nl1 - nl2) > 0
        if agree:
            conc += 1
        else:
            disc += 1
    return conc, disc


def main():
    dotenv.load_dotenv(REPO_ROOT / ".env")
    uri = os.environ["NEO4J_URI"]
    user = os.environ["NEO4J_USER"]
    password = os.environ["NEO4J_PASSWORD"]
    driver = GraphDatabase.driver(uri, auth=(user, password))

    total_conc, total_disc = 0, 0
    per_module_taus = []
    per_project_stats = {}

    try:
        for project in PROJECTS:
            npz_path = SIMILARITY_DIR / f"{project}.npz"
            d = np.load(npz_path, allow_pickle=True)
            nl_id, lean_name, lean_module, truth = d["nl_id"], d["lean_name"], d["lean_module"], d["truth"]

            with driver.session(database=project) as session:
                nl_line = fetch_nl_lines(session)
                lean_order = fetch_lean_order(session)

            by_module = defaultdict(list)
            n_pairs = 0
            n_missing = 0
            for i, cols in enumerate(truth):
                if len(cols) == 0:
                    continue
                nline = nl_line.get(nl_id[i])
                if nline is None:
                    n_missing += len(cols)
                    continue
                for j in cols:
                    module = lean_module[j]
                    key = (module, lean_name[j])
                    lorder = lean_order.get(key)
                    if lorder is None:
                        n_missing += 1
                        continue
                    by_module[module].append((lorder, nline))
                    n_pairs += 1

            proj_conc, proj_disc = 0, 0
            for module, pairs in by_module.items():
                if len(pairs) < 2:
                    continue
                c, disc = concordance(pairs)
                proj_conc += c
                proj_disc += disc
                if len(pairs) >= 3:
                    lo_arr, nl_arr = zip(*pairs)
                    tau, _ = kendalltau(lo_arr, nl_arr)
                    if not np.isnan(tau):
                        per_module_taus.append(tau)

            total_conc += proj_conc
            total_disc += proj_disc
            rate = proj_conc / (proj_conc + proj_disc) if (proj_conc + proj_disc) else float("nan")
            per_project_stats[project] = (proj_conc, proj_disc, rate, n_pairs, n_missing)
            print(f"[{project}] {n_pairs} true pairs matched to Neo4j order info "
                  f"({n_missing} missing), {len(by_module)} modules with any true match, "
                  f"concordance={rate:.4f} ({proj_conc} concordant / {proj_disc} discordant)",
                  file=sys.stderr)
    finally:
        driver.close()

    pooled_rate = total_conc / (total_conc + total_disc) if (total_conc + total_disc) else float("nan")
    print(f"\n=== Pooled intra-module order concordance (all 6 projects): {pooled_rate:.4f} "
          f"({total_conc} concordant / {total_disc} discordant / "
          f"{total_conc + total_disc} total comparable pairs) ===", file=sys.stderr)

    taus = np.array(per_module_taus)
    print(f"\nPer-module Kendall tau (modules with >=3 true pairs, n={taus.size} modules):",
          file=sys.stderr)
    print(f"  mean={taus.mean():.4f} median={np.median(taus):.4f} "
          f"pct_positive={float((taus > 0).mean()):.4f} pct_negative={float((taus < 0).mean()):.4f}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
