"""
Permutation importance for category A, computed properly under LOPO CV:
for each held-out project's already-fitted fold model, permute one
feature's values across the *held-out test rows only* (row-order shuffle,
so a one-hot categorical group stays a valid one-hot vector), re-predict
with the same trained model, and measure the drop in pooled ROC-AUC/PR-AUC
versus the true (unpermuted) pooled result.

This is a stricter question than default XGBoost feature_importances_ (gain
accumulated during training, which can overstate a feature that wins a few
early high-gain splits but barely matters for held-out predictions). It
measures how much the model's actual generalization performance -- to a
project it never trained on -- depends on that specific feature's real
values, everything else held fixed.

kind_pair's four one-hot dummy columns are permuted together (one shared
row-order shuffle across all four), not independently -- permuting them
separately would produce invalid combinations (a row with two 1s or zero
1s) that the model was never trained to see, which would measure "what
happens when I feed the model garbage" rather than "how much does it rely
on this categorical signal."
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import numpy as np
import pandas as pd

import build_features_a as fa
import gbm_common as gc
from npz_io import REPO_ROOT
from train_gbm_models import add_balanced_weights, add_dummies

DATA_DIR = REPO_ROOT / "formalizes_gbm_v2"
N_REPEATS = 5
SEED = 0


def main():
    df = pd.read_csv(DATA_DIR / "category_a.csv")
    df, dummy_cols = add_dummies(df, fa.CATEGORICAL_COLS)
    feature_cols = fa.NUMERIC_FEATURE_COLS + dummy_cols
    monotone_map = dict(fa.MONOTONE_MAP)
    for c in dummy_cols:
        monotone_map[c] = 0
    df["sample_weight"] = add_balanced_weights(df, "label", "database", "classification")

    feature_groups = {f: [f] for f in fa.NUMERIC_FEATURE_COLS}
    feature_groups["kind_pair"] = dummy_cols

    rng = np.random.RandomState(SEED)
    baseline_rows = []
    permuted_rows = {name: [] for name in feature_groups}

    for train_df, test_df, held_out in gc.lopo_folds(df, "database"):
        model, calibrator = gc.fit_model(train_df, feature_cols, "label", "classification", "sample_weight", monotone_map)
        pred, raw = gc.predict(model, calibrator, test_df, feature_cols, "classification")
        y_true = test_df["label"].to_numpy()
        baseline_rows.append(pd.DataFrame({"label": y_true, "pred": pred, "raw_pred": raw}))

        for name, cols in feature_groups.items():
            drops = []
            for rep in range(N_REPEATS):
                perm_order = rng.permutation(len(test_df))
                test_perm = test_df.copy()
                test_perm[cols] = test_df[cols].to_numpy()[perm_order]
                pred_p, raw_p = gc.predict(model, calibrator, test_perm, feature_cols, "classification")
                drops.append(pd.DataFrame({"label": y_true, "pred": pred_p, "raw_pred": raw_p, "rep": rep}))
            permuted_rows[name].append(pd.concat(drops, ignore_index=True))

    baseline_pooled = pd.concat(baseline_rows, ignore_index=True)
    baseline_metrics = gc.pooled_metrics(baseline_pooled, "label", "classification")
    print(f"Baseline (true features): roc_auc={baseline_metrics['roc_auc']:.4f}  pr_auc={baseline_metrics['pr_auc']:.4f}")
    print()

    results = []
    for name in feature_groups:
        per_rep_roc, per_rep_pr = [], []
        for rep in range(N_REPEATS):
            rep_pooled = pd.concat(
                [chunk[chunk["rep"] == rep] for chunk in permuted_rows[name]], ignore_index=True
            )
            pm = gc.pooled_metrics(rep_pooled, "label", "classification")
            per_rep_roc.append(baseline_metrics["roc_auc"] - pm["roc_auc"])
            per_rep_pr.append(baseline_metrics["pr_auc"] - pm["pr_auc"])
        results.append({
            "feature": name,
            "roc_auc_drop_mean": np.mean(per_rep_roc),
            "roc_auc_drop_std": np.std(per_rep_roc),
            "pr_auc_drop_mean": np.mean(per_rep_pr),
            "pr_auc_drop_std": np.std(per_rep_pr),
        })

    results_df = pd.DataFrame(results).sort_values("pr_auc_drop_mean", ascending=False)
    pd.set_option("display.width", 120)
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
