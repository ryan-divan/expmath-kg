"""
Ceiling analysis for the proposed triage pipeline: GBM-A ranks each NL row's
top-K Lean candidates, candidates scoring >= t_accept are auto-accepted,
candidates scoring <= t_reject are auto-dropped, and everything in between
(the "gray zone") is sent to an LLM. This script assumes the LLM is a
perfect oracle on the gray zone (it always gets those exactly right) so the
only errors that can survive are:
  - accept-tier false accepts (non-edges with prob >= t_accept)      -> FP
  - reject-tier false rejects (true edges with prob <= t_reject)      -> FN
  - retrieval-ceiling misses (true edges not even in the top-K)       -> FN
A perfect oracle contributes zero error on its own, so it does not change
final precision/recall at all -- widening the gray zone only buys nothing
once it's wide enough to contain every misclassified candidate at the
current thresholds, and just adds LLM calls. What the sweep below is
actually measuring is the Pareto frontier between LLM call volume (gray
zone size) and the ceiling precision/recall the thresholds alone allow --
i.e. "how far can calibrated thresholds carry us for free before the LLM's
real (non-oracle) accuracy starts to matter."

Same LOPO-fold methodology as hungarian_match_a.py / recall_at_k_a.py:
each project scored by a model trained on the other 5.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import numpy as np
import pandas as pd

import build_features_a as fa
from dense_features_a import compute_dense_features
from hungarian_match_a import score_dense_matrix, train_fold_model
from npz_io import PROJECTS, REPO_ROOT, load_npz

DATA_DIR = REPO_ROOT / "formalizes_gbm_v2"
K_VALUES = [5, 10, 20]
T_ACCEPT_VALUES = [0.99, 0.95, 0.90, 0.80, 0.70]
T_REJECT_VALUES = [0.30, 0.15, 0.05, 0.02, 0.01]


def classify(prob_matrix, truth, k, t_accept, t_reject):
    n_nl, n_lean = prob_matrix.shape
    k_eff = min(k, n_lean)
    top_k_idx = np.argpartition(-prob_matrix, kth=k_eff - 1, axis=1)[:, :k_eff]
    top_k_vals = np.take_along_axis(prob_matrix, top_k_idx, axis=1)

    accept_tp = accept_fp = gray_tp = gray_calls = reject_miss = ceiling_miss = 0
    n_true_edges = 0

    for i, matches in enumerate(truth):
        true_set = {int(j) for j in matches}
        if not true_set:
            continue
        n_true_edges += len(true_set)
        row_idx = top_k_idx[i]
        row_vals = top_k_vals[i]
        ceiling_miss += len(true_set - set(row_idx.tolist()))
        # p must be a plain Python float, not a numpy.float32 scalar: comparing
        # np.float32(x) >= <python float threshold> silently compares at
        # float32 precision (NumPy's NEP 50 weak-scalar promotion casts the
        # threshold DOWN to float32 instead of widening x to float64), so e.g.
        # np.float32(0.9) >= 0.90 evaluates True even though the actual value
        # (0.8999999761581421 once widened) is below 0.90. Isotonic
        # calibration output is piecewise-constant, so an entire plateau can
        # sit on the wrong side of a threshold this way -- confirmed to
        # inflate accept_tp by 5x on brownian-motion alone before this fix.
        for j, p in zip(row_idx.tolist(), row_vals.tolist()):
            is_true = j in true_set
            if p >= t_accept:
                if is_true:
                    accept_tp += 1
                else:
                    accept_fp += 1
            elif p <= t_reject:
                if is_true:
                    reject_miss += 1
            else:
                gray_calls += 1
                if is_true:
                    gray_tp += 1

    tp = accept_tp + gray_tp
    fp = accept_fp
    fn = reject_miss + ceiling_miss
    return {
        "n_true_edges": n_true_edges,
        "tp": tp, "fp": fp, "fn": fn,
        "accept_tp": accept_tp, "accept_fp": accept_fp,
        "gray_tp": gray_tp, "gray_calls": gray_calls,
        "reject_miss": reject_miss, "ceiling_miss": ceiling_miss,
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "recall": tp / n_true_edges if n_true_edges else float("nan"),
    }


def main():
    base_df = pd.read_csv(DATA_DIR / "category_a.csv")
    per_project = {}
    for project in PROJECTS:
        print(f"scoring {project} ...")
        model, calibrator, feature_cols = train_fold_model(base_df, project)
        features, dense_cols, lean_name = compute_dense_features(project)
        assert dense_cols == feature_cols, (dense_cols, feature_cols)
        prob_matrix = score_dense_matrix(model, calibrator, feature_cols, features)
        truth = load_npz(project)["truth"]
        per_project[project] = (prob_matrix, truth)

    rows = []
    for k in K_VALUES:
        for t_accept in T_ACCEPT_VALUES:
            for t_reject in T_REJECT_VALUES:
                if t_reject >= t_accept:
                    continue
                agg = None
                for project, (prob_matrix, truth) in per_project.items():
                    r = classify(prob_matrix, truth, k, t_accept, t_reject)
                    r["n_nl"] = len(truth)
                    if agg is None:
                        agg = {key: 0 for key in r}
                    for key in agg:
                        agg[key] += r[key]
                agg["precision"] = agg["tp"] / (agg["tp"] + agg["fp"]) if (agg["tp"] + agg["fp"]) else float("nan")
                agg["recall"] = agg["tp"] / agg["n_true_edges"] if agg["n_true_edges"] else float("nan")
                agg["accept_precision"] = (
                    agg["accept_tp"] / (agg["accept_tp"] + agg["accept_fp"])
                    if (agg["accept_tp"] + agg["accept_fp"]) else float("nan")
                )
                agg["gray_calls_per_nl_row"] = agg["gray_calls"] / agg["n_nl"]
                agg["k"] = k
                agg["t_accept"] = t_accept
                agg["t_reject"] = t_reject
                rows.append(agg)
                print(f"K={k:2d} t_accept={t_accept:.2f} t_reject={t_reject:.2f}  "
                      f"P={agg['precision']:.4f} R={agg['recall']:.4f}  "
                      f"accept_P={agg['accept_precision']:.4f}  "
                      f"gray_calls/row={agg['gray_calls_per_nl_row']:.3f}  "
                      f"reject_miss={agg['reject_miss']:4d} ceiling_miss={agg['ceiling_miss']:4d} accept_fp={agg['accept_fp']:4d}")

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "triage_pipeline_oracle_sweep.csv", index=False)
    return df


if __name__ == "__main__":
    main()
