# -*- coding: utf-8 -*-
"""Cross-version comparison: scores prompt versions 1, 2, and 3 (see
prompts/README's "Prompts" section) - all three arms of each, all on
`gemini-3.1-pro-preview` - so any precision/recall difference is
attributable to the match-criteria wording alone, holding model and
candidate data fixed.

Reuses `evaluate_llm_blueprint.py`'s metric functions and
`evaluate_ordering_ablation.py`'s retrieval-rank-aware baseline/McNemar
helpers (imported directly, not copy-pasted) - same scoring machinery as
every other evaluator in this folder.

    python evaluate_prompt_versions.py --v1-run-date 20260806 --v2v3-run-date 20260807
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import evaluate_ordering_ablation as gem  # reuse its retrieval-rank-aware helpers
import evaluate_llm_blueprint as base

DATA_DIR = Path(__file__).resolve().parent / "data"
VERDICTS_DIR = DATA_DIR / "verdicts"
SUMMARIES_DIR = DATA_DIR / "summaries"
PROJECTS_LABEL = "carleson-ergodictheory-pfr"
MODEL_LABEL = "gemini-3.1-pro-preview"
ARMS = ["random", "ranked", "ranked_cosine"]
ARM_LABELS = {"random": "1. random", "ranked": "2. ranked", "ranked_cosine": "3. ranked+cosine"}
VERSIONS = ["v1", "v2", "v3"]


def verdicts_path(version: str, arm: str, run_date: str) -> Path:
    prefix = "llm_blueprint_verdicts" if version == "v1" else f"llm_blueprint_verdicts_{version}"
    return VERDICTS_DIR / f"{prefix}_{arm}_{PROJECTS_LABEL}_{run_date}_{MODEL_LABEL}.jsonl"


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, "r", encoding="utf-8")]


def score_arm(rows: list[dict]) -> dict:
    cm = base.confusion(rows)
    m = base.prf1(cm)
    return {
        "n_rows": len(rows),
        "slot_level": {"confusion": cm, **m},
        "row_level": base.row_edit_distance_stats(rows),
        "retrieval_ceiling": base.retrieval_ceiling_recall(rows),
        "verdict_vs_truth_crosstab": {f"{k[0]}|{k[1]}": v for k, v in base.verdict_vs_truth_crosstab(rows).items()},
        "baseline_top1_retrieval_rank": gem.baseline_top1_retrieval_rank(rows),
        "mcnemar_vs_baseline": gem.mcnemar_vs_retrieval_rank_baseline(rows),
        "bootstrap_ci": base.bootstrap_ci(rows),
        "confidently_wrong_rate": base.confidently_wrong_rate(rows),
        "false_no_match_verdict_rate": base.false_no_match_verdict_rate(rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1-run-date", default="20260806", help="version 1's gemini-3.1-pro-preview run date")
    parser.add_argument("--v2v3-run-date", required=True, help="versions 2/3's gemini-3.1-pro-preview run date")
    args = parser.parse_args()
    run_dates = {"v1": args.v1_run_date, "v2": args.v2v3_run_date, "v3": args.v2v3_run_date}

    results = {}
    rows_by_version_arm = {}
    for version in VERSIONS:
        for arm in ARMS:
            path = verdicts_path(version, arm, run_dates[version])
            rows = load_rows(path)
            rows_by_version_arm[(version, arm)] = rows
            results[(version, arm)] = score_arm(rows)

    print("=" * 100)
    print("PROMPT VERSION COMPARISON - v1 vs v2 vs v3, all three arms, all on gemini-3.1-pro-preview")
    print("(carleson + ergodic-theory + pfr, 1,000 rows/arm)")
    print("=" * 100)

    header = f"{'metric':<28}" + "".join(
        f"{ARM_LABELS[a] + ' (' + v + ')':>22}" for a in ARMS for v in VERSIONS
    )
    print(header)
    print("-" * len(header))

    def row(label, fmt, getter):
        vals = [getter(results[(v, a)]) for a in ARMS for v in VERSIONS]
        print(f"{label:<28}" + "".join(f"{fmt.format(x):>22}" for x in vals))

    row("slot precision", "{:.4f}", lambda r: r["slot_level"]["precision"])
    row("slot recall", "{:.4f}", lambda r: r["slot_level"]["recall"])
    row("slot F1", "{:.4f}", lambda r: r["slot_level"]["f1"])
    row("slot accuracy", "{:.4f}", lambda r: r["slot_level"]["accuracy"])
    row("row exact-match rate", "{:.4f}", lambda r: r["row_level"]["exact_match_rate"])
    row("mean edit distance", "{:.4f}", lambda r: r["row_level"]["mean_edit_distance"])
    row("recall (recoverable rows)", "{:.4f}", lambda r: r["retrieval_ceiling"]["llm_recall_over_recoverable_rows_only"])
    row("confidently-wrong rate", "{:.4f}", lambda r: r["confidently_wrong_rate"]["confidently_wrong_rate_of_misses"])
    row("false no_match rate", "{:.4f}", lambda r: r["false_no_match_verdict_rate"]["false_no_match_verdict_rate"])

    print("\noverall_verdict vs ground-truth cardinality crosstab:")
    for arm in ARMS:
        for version in VERSIONS:
            print(f"  {ARM_LABELS[arm]} ({version}): {results[(version, arm)]['verdict_vs_truth_crosstab']}")

    print("\npaired McNemar on row-exact-match, same arm across versions, joined by (project, nl_id):")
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
            print(f"  {arm} {v1} vs {v2}: n={r['n_shared_rows']}, {v1}-only-right={r['a_only_right']}, "
                  f"{v2}-only-right={r['b_only_right']}, chi2={r['chi2']:.3f} -> {sig}")

    summary = {
        f"{version}|{arm}": results[(version, arm)]
        for version in VERSIONS for arm in ARMS
    }
    summary["pairwise_mcnemar_row_exact_match"] = pairwise
    out_path = SUMMARIES_DIR / f"prompt_version_comparison_{PROJECTS_LABEL}_{MODEL_LABEL}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote full summary to {out_path}")


if __name__ == "__main__":
    main()
