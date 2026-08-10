# -*- coding: utf-8 -*-
"""Scores the three ordering-ablation arms as rerun on claude-opus-5
(effort="max"), and compares against the original gemini-3.1-pro-preview
summary (data/summaries/ordering_ablation_summary_carleson-ergodictheory-pfr_20260806_gemini-3.1-pro-preview.json,
written by evaluate_ordering_ablation.py) when it exists, on the same 1,000 rows/arm.

Reuses the same scoring machinery as evaluate_ordering_ablation.py
(../evaluate_llm_blueprint.py's confusion/prf1/etc., plus that script's own
baseline_top1_retrieval_rank/mcnemar_vs_retrieval_rank_baseline/paired_mcnemar,
imported directly rather than copy-pasted) - only the input files and the
printed header differ.

    python evaluate_ordering_ablation_opus5.py
"""
from __future__ import annotations

import json
from pathlib import Path

import evaluate_ordering_ablation as gem  # reuse its helper functions directly
import evaluate_llm_blueprint as base

DATA_DIR = Path(__file__).resolve().parent / "data"
VERDICTS_DIR = DATA_DIR / "verdicts"
SUMMARIES_DIR = DATA_DIR / "summaries"
ARMS = ["random", "ranked", "ranked_cosine"]
ARM_LABELS = {"random": "1. random", "ranked": "2. ranked", "ranked_cosine": "3. ranked+cosine"}
PROJECTS_LABEL = "carleson-ergodictheory-pfr"
RUN_DATE = "20260807"
MODEL_LABEL = "claude-opus-5-max"
GEMINI_RUN_DATE = "20260806"
GEMINI_MODEL_LABEL = "gemini-3.1-pro-preview"


def load_rows(arm: str) -> list[dict]:
    path = VERDICTS_DIR / f"llm_blueprint_verdicts_{arm}_{PROJECTS_LABEL}_{RUN_DATE}_{MODEL_LABEL}.jsonl"
    return [json.loads(line) for line in open(path, "r", encoding="utf-8")]


def score_arm(arm: str) -> dict:
    rows = load_rows(arm)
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
    results = {arm: score_arm(arm) for arm in ARMS}

    rows_by_arm = {arm: load_rows(arm) for arm in ARMS}
    exact_by_arm = {arm: gem.row_exact_by_key(rows_by_arm[arm]) for arm in ARMS}
    pairwise = {}
    for a1, a2 in [("random", "ranked"), ("random", "ranked_cosine"), ("ranked", "ranked_cosine")]:
        pairwise[f"{a1}_vs_{a2}"] = gem.paired_mcnemar(exact_by_arm[a1], exact_by_arm[a2])
    results["pairwise_mcnemar_row_exact_match"] = pairwise

    print("=" * 78)
    print("CANDIDATE-ORDERING ABLATION - cross-arm comparison")
    print("(carleson + ergodic-theory + pfr, 1,000 rows, claude-opus-5, effort=\"max\")")
    print("=" * 78)

    header = f"{'metric':<32}" + "".join(f"{ARM_LABELS[a]:>18}" for a in ARMS)
    print(header)
    print("-" * len(header))

    def row(label, fmt, getter):
        vals = [getter(results[a]) for a in ARMS]
        print(f"{label:<32}" + "".join(f"{fmt.format(v):>18}" for v in vals))

    row("slot precision", "{:.4f}", lambda r: r["slot_level"]["precision"])
    row("slot recall", "{:.4f}", lambda r: r["slot_level"]["recall"])
    row("slot F1", "{:.4f}", lambda r: r["slot_level"]["f1"])
    row("slot accuracy", "{:.4f}", lambda r: r["slot_level"]["accuracy"])
    row("  precision 95% CI lo", "{:.4f}", lambda r: r["bootstrap_ci"]["precision_95ci"][0])
    row("  precision 95% CI hi", "{:.4f}", lambda r: r["bootstrap_ci"]["precision_95ci"][1])
    row("row exact-match rate", "{:.4f}", lambda r: r["row_level"]["exact_match_rate"])
    row("mean edit distance", "{:.4f}", lambda r: r["row_level"]["mean_edit_distance"])
    row("recall (recoverable rows)", "{:.4f}", lambda r: r["retrieval_ceiling"]["llm_recall_over_recoverable_rows_only"])
    row("baseline(top1) precision", "{:.4f}", lambda r: r["baseline_top1_retrieval_rank"]["precision"])
    row("baseline(top1) recall", "{:.4f}", lambda r: r["baseline_top1_retrieval_rank"]["recall"])
    row("McNemar chi2 vs baseline", "{:.2f}", lambda r: r["mcnemar_vs_baseline"]["chi2"])
    row("confidently-wrong rate", "{:.4f}", lambda r: r["confidently_wrong_rate"]["confidently_wrong_rate_of_misses"])
    row("false no_match rate", "{:.4f}", lambda r: r["false_no_match_verdict_rate"]["false_no_match_verdict_rate"])

    print("\noverall_verdict vs ground-truth cardinality crosstab:")
    for arm in ARMS:
        print(f"  {ARM_LABELS[arm]}: {results[arm]['verdict_vs_truth_crosstab']}")

    print("\npaired McNemar on row-exact-match, same NL statements joined by (project, nl_id):")
    for pair, r in pairwise.items():
        a1, a2 = pair.split("_vs_")
        sig = "significant (p<0.05)" if r["chi2"] > 3.841 else "not significant"
        print(f"  {a1} vs {a2}: n={r['n_shared_rows']}, {a1}-only-right={r['a_only_right']}, "
              f"{a2}-only-right={r['b_only_right']}, chi2={r['chi2']:.3f} -> {sig}")

    out_path = SUMMARIES_DIR / f"ordering_ablation_summary_{PROJECTS_LABEL}_{RUN_DATE}_{MODEL_LABEL}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote full summary to {out_path}")

    # Cross-model comparison against the original gemini-3.1-pro-preview summary,
    # if it's been generated - same rows/arms, different model, so a direct
    # side-by-side is meaningful.
    gemini_summary_path = SUMMARIES_DIR / f"ordering_ablation_summary_{PROJECTS_LABEL}_{GEMINI_RUN_DATE}_{GEMINI_MODEL_LABEL}.json"
    if gemini_summary_path.exists():
        with open(gemini_summary_path, "r", encoding="utf-8") as f:
            gemini_results = json.load(f)
        print("\n" + "=" * 78)
        print("CROSS-MODEL: gemini-3.1-pro-preview vs claude-opus-5 (effort=\"max\")")
        print("=" * 78)
        cross_header = f"{'metric':<28}" + "".join(f"{ARM_LABELS[a] + ' (gem)':>20}{ARM_LABELS[a] + ' (opus5)':>20}" for a in ARMS)
        print(cross_header)
        print("-" * len(cross_header))

        def cross_row(label, fmt, getter):
            cells = []
            for a in ARMS:
                cells.append(fmt.format(getter(gemini_results[a])))
                cells.append(fmt.format(getter(results[a])))
            print(f"{label:<28}" + "".join(f"{c:>20}" for c in cells))

        cross_row("slot precision", "{:.4f}", lambda r: r["slot_level"]["precision"])
        cross_row("slot recall", "{:.4f}", lambda r: r["slot_level"]["recall"])
        cross_row("slot F1", "{:.4f}", lambda r: r["slot_level"]["f1"])
        cross_row("row exact-match rate", "{:.4f}", lambda r: r["row_level"]["exact_match_rate"])
    else:
        print(f"\n(no {gemini_summary_path.name} found - skipping cross-model comparison; "
              f"run evaluate_ordering_ablation.py first to enable it)")


if __name__ == "__main__":
    main()
