"""
Stage 5: combines Stage 1's accept-tier predictions with Stage 4's real
(non-oracle) gray-zone LLM verdicts into one final predicted edge set per
project, and scores it against ground truth -- the real analogue of
../scripts/blueprint_generation/gbm_v2/triage_pipeline_oracle.py's sweep,
now that an actual LLM decided the gray zone instead of a perfect oracle.
Compare this run's pooled precision/recall against that sweep's ceiling
numbers (see README.md) to see how much of the oracle ceiling the real
prompt actually captures.

    python combine_and_evaluate.py
"""
import json

import pandas as pd

import config
from npz_io import PROJECTS, load_npz


def main():
    accept_df = pd.read_csv(config.DATA_DIR / "accept_tier.csv")

    gray_verdicts = []
    with open(config.DATA_DIR / "gray_zone_verdicts.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            gray_verdicts.append(json.loads(line))

    pred_edges = {p: set() for p in PROJECTS}
    for _, r in accept_df.iterrows():
        pred_edges[r["project"]].add((int(r["nl_row"]), int(r["lean_idx"])))

    gray_tp = gray_fp = gray_fn = 0
    for row in gray_verdicts:
        for c, v in zip(row["candidates"], row["verdict"]["candidates"]):
            if v["verdict"] == "match":
                pred_edges[row["project"]].add((row["nl_row"], c["lean_idx"]))
                if c["is_true_local_match"]:
                    gray_tp += 1
                else:
                    gray_fp += 1
            elif c["is_true_local_match"]:
                gray_fn += 1

    print(f"gray-zone LLM verdicts: correct matches={gray_tp}  false accepts={gray_fp}  false rejects={gray_fn}  "
          f"(gray_precision={gray_tp / (gray_tp + gray_fp) if (gray_tp + gray_fp) else float('nan'):.4f})\n")

    results = []
    for project in PROJECTS:
        truth = load_npz(project)["truth"]
        true_edges = {(i, int(j)) for i, matches in enumerate(truth) for j in matches}
        pred = pred_edges[project]
        tp = len(pred & true_edges)
        fp = len(pred - true_edges)
        fn = len(true_edges - pred)
        precision = tp / len(pred) if pred else float("nan")
        recall = tp / len(true_edges) if true_edges else float("nan")
        results.append({
            "project": project, "n_true_edges": len(true_edges), "n_pred_edges": len(pred),
            "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
        })
        print(f"{project:20s} true_edges={len(true_edges):4d} pred_edges={len(pred):4d} "
              f"TP={tp:4d} FP={fp:4d} FN={fn:4d} precision={precision:.4f} recall={recall:.4f}")

    df = pd.DataFrame(results)
    tp_sum, fp_sum, fn_sum = df["tp"].sum(), df["fp"].sum(), df["fn"].sum()
    true_sum, pred_sum = df["n_true_edges"].sum(), df["n_pred_edges"].sum()
    print(f"\n{'POOLED':20s} true_edges={true_sum:4d} pred_edges={pred_sum:4d} "
          f"TP={tp_sum:4d} FP={fp_sum:4d} FN={fn_sum:4d} "
          f"precision={tp_sum / pred_sum:.4f} recall={tp_sum / true_sum:.4f}")

    df.to_csv(config.DATA_DIR / "final_pipeline_results.csv", index=False)
    print(f"\nwrote per-project results -> {config.DATA_DIR / 'final_pipeline_results.csv'}")


if __name__ == "__main__":
    main()
