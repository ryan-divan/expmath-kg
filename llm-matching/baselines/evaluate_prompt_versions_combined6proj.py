# -*- coding: utf-8 -*-
"""Combines the carleson/ergodic-theory/pfr run (2026-08-06/08) and the
sphere-eversion/flt/brownian-motion run (2026-08-10) into ONE six-project
comparison, in the exact JSON shape the metric-deep-dive artifact consumes
(`prompt_version_deepdive_*.json`) - per user instruction 2026-08-10 to
"update the artifact to include the stats" for the second run rather than
publish it as a disconnected second table.

Concatenates each version×arm's verdict rows across BOTH runs and
recomputes every metric (slot-level confusion, bootstrap CIs, miss-mode
rates, crosstabs, per-project breakdown now over 6 projects, and the
pairwise McNemar significance tests) from that combined 1,932-row/arm set -
this is NOT a weighted average of the two runs' already-computed metrics,
which would be mathematically wrong for ratios/CIs; it's the same scorer
run once on the union of rows, exactly as if it had been one 1,932-row/arm
run from the start.

    python evaluate_prompt_versions_combined6proj.py
"""
from __future__ import annotations

import json
from pathlib import Path

import evaluate_prompt_versions as epv_3proj
import evaluate_prompt_versions_restproj as epv_rest
import evaluate_ordering_ablation as gem
import evaluate_llm_blueprint as base

DATA_DIR = Path(__file__).resolve().parent / "data"
SUMMARIES_DIR = DATA_DIR / "summaries"

VERSIONS = ["v1", "v2", "v3"]
ARMS = ["random", "ranked", "ranked_cosine"]
COMBINED_LABEL = "all6proj-excl-localiccaratheodory"
MODEL_LABEL = "gemini-3.1-pro-preview"

RUN_DATES_3PROJ = {"v1": "20260806", "v2": "20260808", "v3": "20260808"}
RUN_DATE_RESTPROJ = "20260810"


def score_arm(rows: list[dict]) -> dict:
    cm = base.confusion(rows)
    m = base.prf1(cm)
    return {
        "slot_level": {"confusion": cm, **m},
        "row_level": base.row_edit_distance_stats(rows),
        "bootstrap_ci": base.bootstrap_ci(rows),
        "confidently_wrong_rate": base.confidently_wrong_rate(rows),
        "false_no_match_verdict_rate": base.false_no_match_verdict_rate(rows),
        "verdict_vs_truth_crosstab": {f"{k[0]}|{k[1]}": v for k, v in base.verdict_vs_truth_crosstab(rows).items()},
        "per_project": base.per_project(rows),
    }


def main():
    combined = {}
    rows_by_version_arm = {}
    for version in VERSIONS:
        for arm in ARMS:
            rows_3proj = epv_3proj.load_rows(epv_3proj.verdicts_path(version, arm, RUN_DATES_3PROJ[version]))
            rows_rest = epv_rest.load_rows(epv_rest.verdicts_path(version, arm, RUN_DATE_RESTPROJ))
            rows = rows_3proj + rows_rest
            rows_by_version_arm[(version, arm)] = rows
            combined[f"{version}|{arm}"] = score_arm(rows)
            print(f"{version}/{arm}: {len(rows_3proj)} (3proj) + {len(rows_rest)} (restproj) = {len(rows)} rows")

    print("\npaired McNemar on row-exact-match, recomputed over the combined 1,932 rows/arm:")
    exact_by = {
        (version, arm): gem.row_exact_by_key(rows_by_version_arm[(version, arm)])
        for version in VERSIONS for arm in ARMS
    }
    pairwise = {}
    for arm in ARMS:
        for v1, v2 in [("v1", "v2"), ("v1", "v3"), ("v2", "v3")]:
            r = gem.paired_mcnemar(exact_by[(v1, arm)], exact_by[(v2, arm)])
            pairwise[f"{arm}|{v1}_vs_{v2}"] = r
            sig = "significant (p<0.05)" if r["chi2"] > 3.841 else "not significant"
            print(f"  {arm} {v1} vs {v2}: n={r['n_shared_rows']}, chi2={r['chi2']:.3f} -> {sig}")
    combined["pairwise_mcnemar_row_exact_match"] = pairwise

    out_path = SUMMARIES_DIR / f"prompt_version_deepdive_{COMBINED_LABEL}_{MODEL_LABEL}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)
    print(f"\nwrote combined 6-project deepdive to {out_path}")


if __name__ == "__main__":
    main()
