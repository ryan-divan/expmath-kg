# -*- coding: utf-8 -*-
"""Scores call_v3_opus5.py's --scope all7proj --arm ranked_cosine output (claude-opus-5,
prompt v3, all 7 projects) with the same metric suite evaluate_llm_blueprint.py and
evaluate_v3_opus5_vs_gemini.py use - no Gemini comparison here, since Gemini hasn't been
run on the all7proj scope for v3 (only the 3-project carleson/ergodic-theory/pfr slice
has a matching Gemini run to benchmark against).

    python evaluate_v3_opus5_all7proj.py --effort high
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "old-judge-run"))  # for evaluate_llm_blueprint
import evaluate_llm_blueprint as base  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
OPUS5_V3_OUT_DIR = DATA_DIR / "opus5_v3_output"
SUMMARIES_DIR = DATA_DIR / "summaries"


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_rows(arm: str, effort: str, scope: str) -> list[dict]:
    suffix = "" if scope == "3proj" else f"_{scope}"
    path = OPUS5_V3_OUT_DIR / f"predictions_v3_{arm}_{effort}{suffix}.jsonl"
    rows = load_jsonl(path)
    errored = [r for r in rows if r["error"]]
    if errored:
        raise RuntimeError(f"{len(errored)}/{len(rows)} rows still have errors in {path} - rerun call_v3_opus5.py first")
    return rows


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
    parser.add_argument("--effort", default="high")
    parser.add_argument("--scope", default="all7proj")
    args = parser.parse_args()

    rows = load_rows(args.arm, args.effort, args.scope)
    print(f"loaded {len(rows)} rows from scope={args.scope} arm={args.arm} effort={args.effort}\n")

    cm = base.confusion(rows)
    m = base.prf1(cm)
    row_level = base.row_edit_distance_stats(rows)
    ceiling = base.retrieval_ceiling_recall(rows)
    crosstab = {f"{k[0]}|{k[1]}": v for k, v in base.verdict_vs_truth_crosstab(rows).items()}
    conf_wrong = base.confidently_wrong_rate(rows)
    false_no_match = base.false_no_match_verdict_rate(rows)
    bootstrap = base.bootstrap_ci(rows)
    per_project = base.per_project(rows)
    usage = usage_summary(rows)

    print("=" * 78)
    print(f"claude-opus-5 (effort={args.effort}) - prompt v3, {args.arm}, {args.scope} ({len(rows)} rows)")
    print("=" * 78)
    print(f"confusion: {cm}")
    print(f"precision={m['precision']:.4f}  recall={m['recall']:.4f}  f1={m['f1']:.4f}  accuracy={m['accuracy']:.4f}")
    print(f"precision 95% CI: {bootstrap['precision_95ci']}   recall 95% CI: {bootstrap['recall_95ci']}   f1 95% CI: {bootstrap['f1_95ci']}")
    print(f"\nrow-level: {row_level}")
    print(f"\nretrieval-ceiling recall: {ceiling}")
    print(f"\nconfidently-wrong rate: {conf_wrong}")
    print(f"\nfalse no_match rate: {false_no_match}")
    print("\noverall_verdict vs ground-truth cardinality crosstab:")
    print(f"  {crosstab}")

    print("\nper-project breakdown:")
    for project, stats in per_project.items():
        print(f"  {project}: n={stats['n_rows']}  precision={stats['precision']:.3f}  "
              f"slot_recall={stats['recall']:.3f}  f1={stats['f1']:.3f}  "
              f"exact_match_rate={stats['exact_match_rate']:.3f}  "
              f"recall_over_all_true_edges={stats['retrieval_ceiling']['llm_recall_over_all_true_edges']:.3f}")

    print(f"\nactual cost: {usage['input_tokens']} input / {usage['output_tokens']} output "
          f"({usage['thinking_tokens']} thinking) tokens, ~${usage['cost_usd_at_5_25_per_mtok']:.2f}")

    summary = {
        "arm": args.arm, "scope": args.scope, "effort": args.effort, "n_rows": len(rows),
        "slot_level": {"confusion": cm, **m},
        "row_level": row_level,
        "retrieval_ceiling": ceiling,
        "verdict_vs_truth_crosstab": crosstab,
        "confidently_wrong_rate": conf_wrong,
        "false_no_match_verdict_rate": false_no_match,
        "bootstrap_ci": bootstrap,
        "per_project": per_project,
        "usage": usage,
    }
    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SUMMARIES_DIR / f"v3_opus5_{args.scope}_{args.arm}_{args.effort}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote full summary to {out_path}")


if __name__ == "__main__":
    main()
