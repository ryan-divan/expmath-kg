"""
Tunes the Hungarian null-slot (abstention) threshold against this exact
dataset's own dense-matrix outcomes, rather than reusing 0.5 (an arbitrary
default) or the row-level sampled-dataset's best-F1 threshold (fit on a
differently-distributed, hard-negative-curated population that the full
dense matrix doesn't match).

Reuses the cached (prob_matrix, truth) per project from
hungarian_match_a.py's scoring step (expensive: retrains 6 fold models +
computes 6 dense feature matrices) -- only the cheap part (re-running
Hungarian at each candidate threshold) repeats per grid point.

Criterion: pooled edge-level F1 of the final ASSIGNMENT (after Hungarian's
one-to-one competition is resolved), not pairwise F1 on the raw dense
(prob, label) population -- competition between candidates in the same row/
column means a threshold that looks optimal pairwise isn't necessarily
optimal for the actual assignment this threshold controls.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import pickle

import numpy as np
import pandas as pd

from hungarian_match_a import evaluate_project, hungarian_assign
from npz_io import PROJECTS, REPO_ROOT

DATA_DIR = REPO_ROOT / "formalizes_gbm_v2"
THRESHOLDS = np.arange(0.05, 0.96, 0.05)


def main():
    with open(DATA_DIR / "hungarian_cache.pkl", "rb") as f:
        cache = pickle.load(f)

    rows = []
    for threshold in THRESHOLDS:
        tp = fp = fn = n_pred = n_true = 0
        for project in PROJECTS:
            prob_matrix, truth = cache[project]
            assignment = hungarian_assign(prob_matrix, threshold=threshold)
            result = evaluate_project(project, assignment, truth)
            tp += result["tp"]; fp += result["fp"]; fn += result["fn"]
            n_pred += result["n_pred_edges"]; n_true += result["n_true_edges"]
        precision = tp / n_pred if n_pred else float("nan")
        recall = tp / n_true if n_true else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append({
            "threshold": round(float(threshold), 2), "n_pred_edges": n_pred,
            "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "edit_distance": fp + fn,
        })

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 120)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    best = table.loc[table["f1"].idxmax()]
    print(f"\nBest pooled F1 at threshold={best['threshold']}: precision={best['precision']:.4f} recall={best['recall']:.4f} f1={best['f1']:.4f}")
    return table


if __name__ == "__main__":
    main()
