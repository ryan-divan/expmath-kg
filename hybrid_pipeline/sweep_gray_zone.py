"""
Scratch analysis (not part of the pipeline): projects what pooled P/R/F1/F2
would be if the accept/reject thresholds were retuned, using only data we
already have -- no new LLM calls. Only the SHRINK-the-gray-zone direction is
simulated (t_hi <= 0.90, t_lo >= 0.05): every candidate that would move into
auto-accept/auto-reject under a narrower window is already a real gray-zone
candidate with a real ground-truth label, so no assumption is needed. The
opposite direction (widening past 0.90/0.05) can't be projected this way --
it would require real LLM judgments on candidates that were never sent to
the LLM at all.

    python sweep_gray_zone.py
"""
import json

import numpy as np
import pandas as pd

import config  # noqa: F401 - side effect: adds scripts/blueprint_generation to sys.path for npz_io
from npz_io import PROJECTS, load_npz


def load_verdict_rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def flatten(rows):
    out = []
    for row in rows:
        for c, v in zip(row["candidates"], row["verdict"]["candidates"]):
            out.append((row["project"], c["a_score"], c["is_true_local_match"], v["verdict"] == "match"))
    return out


accept_df = pd.read_csv("data/accept_tier.csv")
true_edges_total = sum(sum(len(m) for m in load_npz(p)["truth"]) for p in PROJECTS)
accept_tp = int(accept_df["is_true_local_match"].sum())
accept_fp = len(accept_df) - accept_tp
print(f"fixed accept-tier (score>=0.90): tp={accept_tp} fp={accept_fp}")
print(f"true_edges_total={true_edges_total}")


def f1(p, r):
    return 2 * p * r / (p + r) if (p + r) else float("nan")


def f2(p, r):
    return 5 * p * r / (4 * p + r) if (4 * p + r) else float("nan")


def sweep(records, label):
    a_scores = np.array([r[1] for r in records])
    is_true = np.array([r[2] for r in records])
    llm_match = np.array([r[3] for r in records])
    print(f"\n=== {label}: {len(records)} gray-zone candidates ({is_true.sum()} true matches among them) ===")

    thresholds = np.round(np.arange(0.05, 0.901, 0.01), 2)
    best_f1 = (-1, None, None)
    best_f2 = (-1, None, None)
    grid = []
    for t_hi in thresholds:
        for t_lo in thresholds:
            if t_lo > t_hi:
                continue
            auto_accept = a_scores >= t_hi
            auto_reject = a_scores <= t_lo
            judged = ~auto_accept & ~auto_reject
            tp = accept_tp + is_true[auto_accept].sum() + (is_true[judged] & llm_match[judged]).sum()
            fp = accept_fp + (~is_true[auto_accept]).sum() + (~is_true[judged] & llm_match[judged]).sum()
            p = tp / (tp + fp) if (tp + fp) else float("nan")
            r = tp / true_edges_total
            v1, v2 = f1(p, r), f2(p, r)
            grid.append((t_lo, t_hi, p, r, v1, v2))
            if v1 == v1 and v1 > best_f1[0]:
                best_f1 = (v1, t_lo, t_hi, p, r, v2)
            if v2 == v2 and v2 > best_f2[0]:
                best_f2 = (v2, t_lo, t_hi, p, r, v1)

    cur = next(g for g in grid if g[0] == 0.05 and g[1] == 0.90)
    print(f"current (t_lo=0.05, t_hi=0.90): P={cur[2]:.4f} R={cur[3]:.4f} F1={cur[4]:.4f} F2={cur[5]:.4f}")
    print(f"F1-optimal (t_lo={best_f1[1]:.2f}, t_hi={best_f1[2]:.2f}): P={best_f1[3]:.4f} R={best_f1[4]:.4f} F1={best_f1[0]:.4f} F2={best_f1[5]:.4f}")
    print(f"F2-optimal (t_lo={best_f2[1]:.2f}, t_hi={best_f2[2]:.2f}): P={best_f2[3]:.4f} R={best_f2[4]:.4f} F2={best_f2[0]:.4f} F1={best_f2[5]:.4f}")
    return grid


if __name__ == "__main__":
    opus_records = flatten(load_verdict_rows("data/claude_verdicts_claude_opus_5.jsonl"))
    gemini_records = flatten(load_verdict_rows("data/gray_zone_verdicts.jsonl"))

    sweep(opus_records, "Opus 5")
    sweep(gemini_records, "Gemini 3.1 Pro Preview")
