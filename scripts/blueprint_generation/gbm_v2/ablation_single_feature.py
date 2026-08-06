"""
Ablation: for categories A, D, E, does the full multi-signal GBM add
consistent value over its single best-importance indicator alone, under the
exact same LOPO CV setup (same folds, same sample weighting, same
calibration)? Answers "is the model earning its complexity" rather than
just reporting feature importance from the combined fit.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import pandas as pd

import gbm_common as gc
from npz_io import REPO_ROOT

DATA_DIR = REPO_ROOT / "formalizes_gbm_v2"


def add_balanced_weights(df, label_col, group_col, task):
    n_groups = df[group_col].nunique()
    if task == "classification":
        counts = df.groupby([group_col, label_col]).size()
        weights = df.apply(lambda r: 0.5 / (n_groups * counts[(r[group_col], r[label_col])]), axis=1)
    else:
        counts = df.groupby(group_col).size()
        weights = df.apply(lambda r: 1.0 / (n_groups * counts[r[group_col]]), axis=1)
    weights = weights.to_numpy(dtype="float64")
    return weights / weights.mean()


def run_single_vs_full(csv_name, single_feature, monotone_sign, task, full_pooled, full_folds):
    df = pd.read_csv(DATA_DIR / csv_name)
    df["sample_weight"] = add_balanced_weights(df, "label", "database", task)
    single_folds, single_pooled = gc.run_lopo_cv(
        df, [single_feature], "label", "database", task,
        weight_col="sample_weight", monotone_map={single_feature: monotone_sign},
    )
    pm_single = gc.pooled_metrics(single_pooled, "label", task)
    print(f"\n  single feature: {single_feature}")
    for group in single_folds:
        sf, ff = single_folds[group], full_folds.get(group, {"insufficient_data": True})
        if sf.get("insufficient_data") or ff.get("insufficient_data"):
            print(f"    {group:20s}  insufficient data")
            continue
        if task == "classification":
            print(
                f"    {group:20s}  single roc_auc={sf['roc_auc']:.4f} pr_auc={sf['pr_auc']:.4f}"
                f"   |   full roc_auc={ff['roc_auc']:.4f} pr_auc={ff['pr_auc']:.4f}"
                f"   |   delta roc_auc={ff['roc_auc']-sf['roc_auc']:+.4f}"
            )
        else:
            print(
                f"    {group:20s}  single mae={sf['mae']:.3f} dev={sf['poisson_deviance']:.3f}"
                f"   |   full mae={ff['mae']:.3f} dev={ff['poisson_deviance']:.3f}"
                f"   |   delta mae={sf['mae']-ff['mae']:+.3f}"
            )
    if task == "classification":
        print(
            f"    {'POOLED':20s}  single roc_auc={pm_single['roc_auc']:.4f} pr_auc={pm_single['pr_auc']:.4f}"
            f"   |   full roc_auc={full_pooled['roc_auc']:.4f} pr_auc={full_pooled['pr_auc']:.4f}"
        )
    else:
        print(
            f"    {'POOLED':20s}  single mae={pm_single['mae']:.3f} dev={pm_single['poisson_deviance']:.3f}"
            f"   |   full mae={full_pooled['mae']:.3f} dev={full_pooled['poisson_deviance']:.3f}"
        )
    return single_folds, pm_single


def main():
    import train_gbm_models as tm
    import build_features_a as fa
    import build_features_d as fd
    import build_features_e as fe

    print("=" * 70, "\nCategory A: full model vs rr_product alone\n", "=" * 70)
    res_a = tm.run_category("Category A", "category_a.csv", fa.CATEGORICAL_COLS, fa.NUMERIC_FEATURE_COLS, fa.MONOTONE_MAP, "classification")
    run_single_vs_full("category_a.csv", "rr_product", 1, "classification", res_a["pooled_metrics"], res_a["fold_results"])

    print("\n", "=" * 70, "\nCategory D: full model vs nl_length alone, vs nested_numbered_label_count alone\n", "=" * 70)
    res_d = tm.run_category("Category D", "category_d.csv", fd.CATEGORICAL_COLS, fd.NUMERIC_FEATURE_COLS, fd.MONOTONE_MAP, "poisson")
    run_single_vs_full("category_d.csv", "nl_length", 1, "poisson", res_d["pooled_metrics"], res_d["fold_results"])
    run_single_vs_full("category_d.csv", "nested_numbered_label_count", 1, "poisson", res_d["pooled_metrics"], res_d["fold_results"])

    print("\n", "=" * 70, "\nCategory E: full model vs cos_row_max alone\n", "=" * 70)
    res_e = tm.run_category("Category E", "category_e.csv", fe.CATEGORICAL_COLS, fe.NUMERIC_FEATURE_COLS, fe.MONOTONE_MAP, "classification")
    run_single_vs_full("category_e.csv", "cos_row_max", 1, "classification", res_e["pooled_metrics"], res_e["fold_results"])


if __name__ == "__main__":
    main()
