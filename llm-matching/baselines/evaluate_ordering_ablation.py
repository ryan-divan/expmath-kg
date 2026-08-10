"""Scores all three ordering-ablation arms and compares them side by side:
does disclosing retrieval order (arm 2) or retrieval order + cosine score
(arm 3) change precision/recall/F1 versus giving the matcher zero
positional information (arm 1, random)?

Reuses `../evaluate_llm_blueprint.py`'s metric functions directly (same
slot-level confusion matrix, row-level edit distance, retrieval-ceiling
recall, verdict-vs-truth crosstab, bootstrap CIs, confidently-wrong rate) -
this is the SAME scoring machinery the original 1,989-row run was judged
with, just re-run per arm on this smaller 1,000-row/3-project slice so
which projects were included can't confound the comparison across arms.

Two of the original's functions are NOT reused as-is:
`baseline_top1_cosine` and its row_edit_distance/mcnemar-adjacent bit both
hardcode `candidate["position"] == 1` to mean "the top-cosine candidate" -
true for arms 2/3 (rank order IS shown order there) but WRONG for arm 1,
where `position` is the shuffled slot and `retrieval_rank` is the original
cosine rank (see build_ordering_datasets.py). Reimplemented here keyed on
`retrieval_rank` instead, which is correct for all three arms uniformly.

No confidence/calibration section here (unlike evaluate_llm_blueprint.py) -
this ablation's prompts dropped per-candidate confidence from the schema
entirely (moved to a separate stage-2 judge, never run for this ablation),
so there's nothing to calibrate.

    python evaluate_ordering_ablation.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "old-judge-run"))
import evaluate_llm_blueprint as base  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
VERDICTS_DIR = DATA_DIR / "verdicts"
SUMMARIES_DIR = DATA_DIR / "summaries"
ARMS = ["random", "ranked", "ranked_cosine"]
ARM_LABELS = {"random": "1. random", "ranked": "2. ranked", "ranked_cosine": "3. ranked+cosine"}
PROJECTS_LABEL = "carleson-ergodictheory-pfr"
RUN_DATE = "20260806"
MODEL_LABEL = "gemini-3.1-pro-preview"


def load_rows(arm: str) -> list[dict]:
    path = VERDICTS_DIR / f"llm_blueprint_verdicts_{arm}_{PROJECTS_LABEL}_{RUN_DATE}_{MODEL_LABEL}.jsonl"
    return [json.loads(line) for line in open(path, "r", encoding="utf-8")]


def baseline_top1_retrieval_rank(rows: list[dict]) -> dict:
    """Same naive baseline as evaluate_llm_blueprint.py's baseline_top1_cosine
    (call only the top-cosine candidate a match) but keyed on `retrieval_rank`
    so it's correct for the shuffled arm 1 too, not just arms 2/3."""
    baseline_rows = []
    for row in rows:
        pred_candidates = [
            {"fl_idx": c["fl_idx"], "verdict": "match" if c["retrieval_rank"] == 1 else "no_match"}
            for c in row["candidates"]
        ]
        baseline_rows.append({"true_fl_idx": row["true_fl_idx"], "candidates": row["candidates"],
                               "verdict": {"candidates": pred_candidates}})
    cm = base.confusion(baseline_rows)
    return {"confusion": cm, **base.prf1(cm)}


def mcnemar_vs_retrieval_rank_baseline(rows: list[dict]) -> dict:
    b = c = 0
    for row in rows:
        true, pred, _ = base.slot_labels(row)
        llm_exact = all(t == p for t, p in zip(true, pred))
        baseline_pred = [1 if cand["retrieval_rank"] == 1 else 0 for cand in row["candidates"]]
        baseline_exact = all(t == p for t, p in zip(true, baseline_pred))
        if llm_exact and not baseline_exact:
            b += 1
        elif not llm_exact and baseline_exact:
            c += 1
    if b + c == 0:
        return {"b_llm_right_baseline_wrong": b, "c_llm_wrong_baseline_right": c, "chi2": 0.0, "note": "no discordant pairs"}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return {"b_llm_right_baseline_wrong": b, "c_llm_wrong_baseline_right": c, "chi2": chi2}


def row_exact_by_key(rows: list[dict]) -> dict[tuple[str, str], bool]:
    out = {}
    for row in rows:
        true, pred, _ = base.slot_labels(row)
        out[(row["project"], row["nl_id"])] = all(t == p for t, p in zip(true, pred))
    return out


def paired_mcnemar(exact_a: dict, exact_b: dict) -> dict:
    """Paired test between two arms on the SAME underlying NL statements (joined by
    (project, nl_id), NOT by file position - batch output order is not guaranteed to
    match input order, verified empirically before relying on this). b = rows arm A
    got exactly right and arm B didn't; c = the reverse."""
    keys = set(exact_a) & set(exact_b)
    b = sum(1 for k in keys if exact_a[k] and not exact_b[k])
    c = sum(1 for k in keys if exact_b[k] and not exact_a[k])
    n = b + c
    chi2 = (abs(b - c) - 1) ** 2 / n if n else 0.0
    return {"n_shared_rows": len(keys), "a_only_right": b, "b_only_right": c, "chi2": chi2}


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
        "baseline_top1_retrieval_rank": baseline_top1_retrieval_rank(rows),
        "mcnemar_vs_baseline": mcnemar_vs_retrieval_rank_baseline(rows),
        "bootstrap_ci": base.bootstrap_ci(rows),
        "confidently_wrong_rate": base.confidently_wrong_rate(rows),
        "false_no_match_verdict_rate": base.false_no_match_verdict_rate(rows),
    }


def main():
    results = {arm: score_arm(arm) for arm in ARMS}

    rows_by_arm = {arm: load_rows(arm) for arm in ARMS}
    exact_by_arm = {arm: row_exact_by_key(rows_by_arm[arm]) for arm in ARMS}
    pairwise = {}
    for a1, a2 in [("random", "ranked"), ("random", "ranked_cosine"), ("ranked", "ranked_cosine")]:
        pairwise[f"{a1}_vs_{a2}"] = paired_mcnemar(exact_by_arm[a1], exact_by_arm[a2])
    results["pairwise_mcnemar_row_exact_match"] = pairwise

    print("=" * 78)
    print("CANDIDATE-ORDERING ABLATION - cross-arm comparison")
    print("(carleson + ergodic-theory + pfr, 1,000 rows, gemini-3.1-pro-preview)")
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
    row("recall (recoverable edges)", "{:.4f}", lambda r: r["retrieval_ceiling"]["llm_recall_over_recoverable_edges_only"])
    row("baseline(top1) precision", "{:.4f}", lambda r: r["baseline_top1_retrieval_rank"]["precision"])
    row("baseline(top1) recall", "{:.4f}", lambda r: r["baseline_top1_retrieval_rank"]["recall"])
    row("McNemar chi2 vs baseline", "{:.2f}", lambda r: r["mcnemar_vs_baseline"]["chi2"])
    row("confidently-wrong rate", "{:.4f}", lambda r: r["confidently_wrong_rate"]["confidently_wrong_rate_of_misses"])
    row("false no_match rate", "{:.4f}", lambda r: r["false_no_match_verdict_rate"]["false_no_match_verdict_rate"])

    print("\noverall_verdict vs ground-truth cardinality crosstab:")
    for arm in ARMS:
        print(f"  {ARM_LABELS[arm]}: {results[arm]['verdict_vs_truth_crosstab']}")

    print("\npaired McNemar on row-exact-match, same NL statements joined by (project, nl_id)")
    print("(NOT by file position - verified batch output order isn't input-order-preserving):")
    for pair, r in pairwise.items():
        a1, a2 = pair.split("_vs_")
        sig = "significant (p<0.05)" if r["chi2"] > 3.841 else "not significant"
        print(f"  {a1} vs {a2}: n={r['n_shared_rows']}, {a1}-only-right={r['a_only_right']}, "
              f"{a2}-only-right={r['b_only_right']}, chi2={r['chi2']:.3f} -> {sig}")

    out_path = SUMMARIES_DIR / f"ordering_ablation_summary_{PROJECTS_LABEL}_{RUN_DATE}_{MODEL_LABEL}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote full summary to {out_path}")


if __name__ == "__main__":
    main()
