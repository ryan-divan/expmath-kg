# -*- coding: utf-8 -*-
"""Benchmarks call_v3_opus5.py's claude-opus-5 output against the existing
gemini-3.1-pro-preview v3 result on the SAME underlying rows (prompt version 3,
one arm, one project) - a pilot comparison before deciding whether to run
claude-opus-5 across all 6 projects.

Both inputs are already in evaluate_llm_blueprint.py's scoring row shape
(project/nl_id/nl_text/true_fl_idx/candidates/verdict) - call_v3_opus5.py writes
that shape directly (no separate reshape step needed, unlike the v1 opus5 rerun),
and the Gemini v3 verdicts file already has it from build_verdicts_from_batch_v2v3.py.

    python evaluate_v3_opus5_vs_gemini.py --project carleson --effort high
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import evaluate_ordering_ablation as gem  # reuse row_exact_by_key / paired_mcnemar
import evaluate_llm_blueprint as base

DATA_DIR = Path(__file__).resolve().parent / "data"
OPUS5_V3_OUT_DIR = DATA_DIR / "opus5_v3_output"
VERDICTS_DIR = DATA_DIR / "verdicts"
SUMMARIES_DIR = DATA_DIR / "summaries"

PROJECTS_LABEL = "carleson-ergodictheory-pfr"
GEMINI_RUN_DATE = "20260808"
GEMINI_MODEL_LABEL = "gemini-3.1-pro-preview"


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_opus5_v3_rows(arm: str, effort: str, project: str | None, pilot: int | None) -> list[dict]:
    suffix = ""
    if project:
        suffix += f"_{project}"
    if pilot:
        suffix += f"_pilot{pilot}"
    path = OPUS5_V3_OUT_DIR / f"predictions_v3_{arm}_{effort}{suffix}.jsonl"
    rows = load_jsonl(path)
    errored = [r for r in rows if r["error"]]
    if errored:
        raise RuntimeError(f"{len(errored)}/{len(rows)} rows still have errors in {path} - rerun call_v3_opus5.py first")
    return rows


def load_gemini_v3_rows(arm: str, project: str | None) -> list[dict]:
    path = VERDICTS_DIR / f"llm_blueprint_verdicts_v3_{arm}_{PROJECTS_LABEL}_{GEMINI_RUN_DATE}_{GEMINI_MODEL_LABEL}.jsonl"
    rows = load_jsonl(path)
    if project:
        rows = [r for r in rows if r["project"] == project]
    return rows


def score(rows: list[dict]) -> dict:
    cm = base.confusion(rows)
    m = base.prf1(cm)
    return {
        "n_rows": len(rows),
        "slot_level": {"confusion": cm, **m},
        "row_level": base.row_edit_distance_stats(rows),
        "retrieval_ceiling": base.retrieval_ceiling_recall(rows),
        "verdict_vs_truth_crosstab": {f"{k[0]}|{k[1]}": v for k, v in base.verdict_vs_truth_crosstab(rows).items()},
        "confidently_wrong_rate": base.confidently_wrong_rate(rows),
        "false_no_match_verdict_rate": base.false_no_match_verdict_rate(rows),
    }


def usage_summary(rows: list[dict]) -> dict:
    total_in = sum(r["usage"]["input_tokens"] for r in rows if r.get("usage"))
    total_out = sum(r["usage"]["output_tokens"] for r in rows if r.get("usage"))
    total_think = sum(r["usage"]["thinking_tokens"] for r in rows if r.get("usage"))
    cost = total_in / 1e6 * 5 + total_out / 1e6 * 25
    return {"input_tokens": total_in, "output_tokens": total_out, "thinking_tokens": total_think,
            "cost_usd_at_5_25_per_mtok": round(cost, 4)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="ranked_cosine")
    parser.add_argument("--project", default=None, help="e.g. carleson - must match what call_v3_opus5.py was run with")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--pilot", type=int, default=None)
    args = parser.parse_args()

    opus5_rows = load_opus5_v3_rows(args.arm, args.effort, args.project, args.pilot)
    gemini_rows_all = load_gemini_v3_rows(args.arm, args.project)

    opus5_keys = {(r["project"], r["nl_id"]) for r in opus5_rows}
    gemini_rows = [r for r in gemini_rows_all if (r["project"], r["nl_id"]) in opus5_keys]
    if len(gemini_rows) != len(opus5_rows):
        missing = opus5_keys - {(r["project"], r["nl_id"]) for r in gemini_rows}
        raise RuntimeError(f"{len(missing)} opus5 rows have no matching Gemini row: {sorted(missing)[:5]}...")

    opus5_result = score(opus5_rows)
    gemini_result = score(gemini_rows)

    label = f"{args.arm}" + (f" / {args.project}" if args.project else "") + f" ({len(opus5_rows)} rows)"
    print("=" * 88)
    print(f"claude-opus-5 (effort={args.effort}) vs gemini-3.1-pro-preview - prompt v3, {label}")
    print("=" * 88)

    header = f"{'metric':<30}{'claude-opus-5 (' + args.effort + ')':>28}{'gemini-3.1-pro-preview':>28}"
    print(header)
    print("-" * len(header))

    def row(label, fmt, getter):
        print(f"{label:<30}{fmt.format(getter(opus5_result)):>28}{fmt.format(getter(gemini_result)):>28}")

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
    print(f"  claude-opus-5:            {opus5_result['verdict_vs_truth_crosstab']}")
    print(f"  gemini-3.1-pro-preview:   {gemini_result['verdict_vs_truth_crosstab']}")

    exact_opus5 = gem.row_exact_by_key(opus5_rows)
    exact_gemini = gem.row_exact_by_key(gemini_rows)
    mcnemar = gem.paired_mcnemar(exact_opus5, exact_gemini)
    sig = "significant (p<0.05)" if mcnemar["chi2"] > 3.841 else "not significant"
    print(f"\npaired McNemar on row-exact-match, joined by (project, nl_id):")
    print(f"  n={mcnemar['n_shared_rows']}, opus5-only-right={mcnemar['a_only_right']}, "
          f"gemini-only-right={mcnemar['b_only_right']}, chi2={mcnemar['chi2']:.3f} -> {sig}")

    opus5_usage = usage_summary(opus5_rows)
    print(f"\nclaude-opus-5 actual cost this run: {opus5_usage['input_tokens']} input / "
          f"{opus5_usage['output_tokens']} output ({opus5_usage['thinking_tokens']} thinking) tokens, "
          f"~${opus5_usage['cost_usd_at_5_25_per_mtok']:.2f}")

    summary = {
        "arm": args.arm, "project": args.project, "effort": args.effort, "n_rows": len(opus5_rows),
        "claude_opus5": opus5_result, "gemini": gemini_result,
        "paired_mcnemar_row_exact_match": mcnemar,
        "claude_opus5_usage": opus5_usage,
    }
    suffix = (f"_{args.project}" if args.project else "") + f"_{args.arm}_{args.effort}"
    out_path = SUMMARIES_DIR / f"v3_opus5_vs_gemini{suffix}.json"
    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote full summary to {out_path}")


if __name__ == "__main__":
    main()
