"""
Full metric battery for category A: full model vs. rr_product alone vs. cos
alone, under the same LOPO CV setup used everywhere else in this pipeline.

Beyond the row-level classification metrics used so far (ROC-AUC, PR-AUC,
Brier, log-loss), this adds the *grouped* ranking metrics the notes doc
(section A) actually cares about for this category's real use case --
picking the single right FL declaration out of the candidate pool for a
given NL row, not just scoring individual (NL,FL) rows in isolation:
  - Hits@1: is the top-scored candidate in the row's group the true match?
  - MRR: mean reciprocal rank of the true match within its group.
Grouping is by (database, nl_id) -- every group in this dataset has exactly
one true positive by construction (build_nl_fl_pairwise_dataset.py samples
one positive + several negatives per NL row).

Single-feature "alone" models are still a fitted+calibrated single-feature
XGBoost model (monotone-constrained), not the raw feature value used
directly as a score -- this matters for Brier/log-loss (which depend on the
actual probability values, not just rank) but not for the rank-based
metrics (ROC-AUC, PR-AUC, Hits@1, MRR), which are invariant to any
monotonic transform of the score.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

import build_features_a as fa
import gbm_common as gc
from npz_io import REPO_ROOT
from train_gbm_models import add_balanced_weights, add_dummies

DATA_DIR = REPO_ROOT / "formalizes_gbm_v2"


def best_f1(y_true, scores):
    thresholds = np.unique(scores)
    best = 0.0
    for t in thresholds:
        pred = (scores >= t).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1))
        fp = np.sum((pred == 1) & (y_true == 0))
        fn = np.sum((pred == 0) & (y_true == 1))
        if tp == 0:
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        best = max(best, f1)
    return best


def hits1_and_mrr(df, label_col, score_col):
    hits, rr = [], []
    for _, g in df.groupby(["database", "nl_id"]):
        if g[label_col].sum() != 1:
            continue
        ranked = g.sort_values(score_col, ascending=False).reset_index(drop=True)
        rank = int(ranked.index[ranked[label_col] == 1][0]) + 1
        hits.append(1 if rank == 1 else 0)
        rr.append(1.0 / rank)
    return float(np.mean(hits)), float(np.mean(rr)), len(hits)


def run_lopo_predictions(df, feature_cols, monotone_map):
    pooled_rows = []
    for train_df, test_df, held_out in gc.lopo_folds(df, "database"):
        model, calibrator = gc.fit_model(train_df, feature_cols, "label", "classification", "sample_weight", monotone_map)
        pred, raw = gc.predict(model, calibrator, test_df, feature_cols, "classification")
        pooled_rows.append(pd.DataFrame({
            "database": held_out,
            "nl_id": test_df["nl_id"].to_numpy(),
            "label": test_df["label"].to_numpy(),
            "pred": pred,
            "raw_pred": raw,
        }))
    return pd.concat(pooled_rows, ignore_index=True)


def full_metric_report(pooled):
    y_true = pooled["label"].to_numpy()
    raw = pooled["raw_pred"].to_numpy()
    calibrated = np.clip(pooled["pred"].to_numpy(), 1e-9, 1 - 1e-9)
    hits1, mrr, n_groups = hits1_and_mrr(pooled, "label", "raw_pred")
    pm = gc.pooled_metrics(pooled, "label", "classification")
    return {
        "n_rows": len(pooled),
        "n_positives": int(y_true.sum()),
        "n_groups": n_groups,
        "roc_auc": pm["roc_auc"],
        "pr_auc": pm["pr_auc"],
        "brier": pm["brier"],
        "log_loss": log_loss(y_true, calibrated),
        "best_f1": best_f1(y_true, raw),
        "hits_at_1": hits1,
        "mrr": mrr,
    }


def main():
    base_df = pd.read_csv(DATA_DIR / "category_a.csv")

    df_full, dummy_cols = add_dummies(base_df.copy(), fa.CATEGORICAL_COLS)
    feature_cols_full = fa.NUMERIC_FEATURE_COLS + dummy_cols
    monotone_full = dict(fa.MONOTONE_MAP)
    for c in dummy_cols:
        monotone_full[c] = 0
    df_full["sample_weight"] = add_balanced_weights(df_full, "label", "database", "classification")
    pooled_full = run_lopo_predictions(df_full, feature_cols_full, monotone_full)

    reports = {"Full model (9 signals)": full_metric_report(pooled_full)}

    for single_feature in ["rr_product", "cos"]:
        df_single = base_df.copy()
        df_single["sample_weight"] = add_balanced_weights(df_single, "label", "database", "classification")
        pooled_single = run_lopo_predictions(df_single, [single_feature], {single_feature: 1})
        reports[f"{single_feature} alone"] = full_metric_report(pooled_single)

    metrics_order = ["n_rows", "n_positives", "n_groups", "roc_auc", "pr_auc", "brier", "log_loss", "best_f1", "hits_at_1", "mrr"]
    table = pd.DataFrame(reports).loc[metrics_order]
    pd.set_option("display.width", 120)
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
