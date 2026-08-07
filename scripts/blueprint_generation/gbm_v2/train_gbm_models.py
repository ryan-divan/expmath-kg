"""
Trains and LOPO-cross-validates the five FORMALIZES-signal GBM models
(categories A/B/D/E/F), using the feature CSVs each build_features_*.py
writes to formalizes_gbm_v2/. Run the build scripts first if those CSVs
don't exist yet or need refreshing.

Usage: python train_gbm_models.py
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import json
import pickle
import sys

import numpy as np
import pandas as pd

import gbm_common as gc
from npz_io import REPO_ROOT

DATA_DIR = REPO_ROOT / "formalizes_gbm_v2"
MODEL_DIR = DATA_DIR / "models"


def add_dummies(df, categorical_cols):
    """One-hot encodes each categorical column; returns (df_with_dummies,
    list_of_new_dummy_column_names). XGBoost's monotone_constraints needs a
    flat numeric feature list, so categoricals go in as unconstrained (0)
    dummies rather than native category dtype."""
    dummy_cols = []
    out = df.copy()
    for col in categorical_cols:
        dummies = pd.get_dummies(out[col], prefix=col, dtype=int)
        dummy_cols.extend(dummies.columns.tolist())
        out = pd.concat([out, dummies], axis=1)
    return out, dummy_cols


def add_balanced_weights(df, label_col, group_col, task):
    """Each project contributes equal total sample weight; within a project,
    classification additionally balances positive vs negative class weight
    (0.5/0.5 split) -- same scheme as scripts/lean/pairwise_common.py, so
    results are comparable to the older pooled-split models on that axis.

    Rescaled to mean 1 (not sum 1) before returning: XGBoost's
    min_child_weight is a threshold on the *sum of weights in a leaf*, on
    the same scale as raw row counts by default. A probability-mass-style
    weighting (summing to 1 across the whole dataset) makes min_child_weight
    unreachable by any split -- every fold silently collapsed to a
    zero-split root node until this was caught (best_iteration=0, uniform
    predictions, zero feature importance in every category)."""
    n_groups = df[group_col].nunique()
    if task == "classification":
        counts = df.groupby([group_col, label_col]).size()
        weights = df.apply(
            lambda r: 0.5 / (n_groups * counts[(r[group_col], r[label_col])]), axis=1
        )
    else:
        counts = df.groupby(group_col).size()
        weights = df.apply(lambda r: 1.0 / (n_groups * counts[r[group_col]]), axis=1)
    weights = weights.to_numpy(dtype=np.float64)
    return weights / weights.mean()


def run_category(name, csv_name, categorical_cols, numeric_cols, monotone_map, task, label_col="label"):
    df = pd.read_csv(DATA_DIR / csv_name)
    df, dummy_cols = add_dummies(df, categorical_cols)
    feature_cols = numeric_cols + dummy_cols
    full_monotone_map = dict(monotone_map)
    for c in dummy_cols:
        full_monotone_map[c] = 0

    df["sample_weight"] = add_balanced_weights(df, label_col, "database", task)

    fold_results, pooled = gc.run_lopo_cv(
        df, feature_cols, label_col, "database", task,
        weight_col="sample_weight", monotone_map=full_monotone_map,
    )
    pm = gc.print_report(name, fold_results, pooled, label_col, task)

    model, calibrator, importances = gc.fit_final_model(
        df, feature_cols, label_col, task, weight_col="sample_weight", monotone_map=full_monotone_map,
    )
    print(f"  top features: {importances.head(6).round(4).to_dict()}")
    save_model(name.split(":")[0].strip(), model, calibrator, feature_cols, task, categorical_cols)
    return {"pooled_metrics": pm, "fold_results": fold_results, "importances": importances}


def save_model(short_name, model, calibrator, feature_cols, task, categorical_cols):
    """Persists the model actually meant for downstream use: the XGBoost
    booster (native JSON format -- portable, not a pickle of the whole
    sklearn wrapper), the isotonic calibrator (classification only, so raw
    scores map to real 0-1 confidence), and the exact feature/column
    metadata a caller needs to reproduce the same one-hot encoding at
    inference time."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_DIR / f"{short_name}_xgb.json"))
    if calibrator is not None:
        with open(MODEL_DIR / f"{short_name}_calibrator.pkl", "wb") as f:
            pickle.dump(calibrator, f)
    with open(MODEL_DIR / f"{short_name}_metadata.json", "w") as f:
        json.dump({
            "feature_cols": feature_cols,
            "categorical_cols": categorical_cols,
            "task": task,
        }, f, indent=2)


def main():
    import build_features_a as fa
    import build_features_b as fb
    import build_features_d as fd
    import build_features_e as fe
    import build_features_f as ff

    results = {}
    results["A"] = run_category(
        "Category A: pairwise NL<->FL match-quality", "category_a.csv",
        fa.CATEGORICAL_COLS, fa.NUMERIC_FEATURE_COLS, fa.MONOTONE_MAP, "classification",
    )
    results["B"] = run_category(
        "Category B: FL-FL sibling relationship", "category_b.csv",
        fb.CATEGORICAL_COLS, fb.NUMERIC_FEATURE_COLS, fb.MONOTONE_MAP, "classification",
    )
    results["D"] = run_category(
        "Category D: NL-node multiplicity (Poisson count regression)", "category_d.csv",
        fd.CATEGORICAL_COLS, fd.NUMERIC_FEATURE_COLS, fd.MONOTONE_MAP, "poisson",
    )
    results["E"] = run_category(
        "Category E: NL-node existence", "category_e.csv",
        fe.CATEGORICAL_COLS, fe.NUMERIC_FEATURE_COLS, fe.MONOTONE_MAP, "classification",
    )
    results["F"] = run_category(
        "Category F: FL-node existence", "category_f.csv",
        ff.CATEGORICAL_COLS, ff.NUMERIC_FEATURE_COLS, ff.MONOTONE_MAP, "classification",
    )

    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    for name, r in results.items():
        pm = r["pooled_metrics"]
        if "roc_auc" in pm:
            print(f"  {name}: pooled roc_auc={pm['roc_auc']:.4f}  pr_auc={pm['pr_auc']:.4f}  brier={pm['brier']:.4f}")
        else:
            print(f"  {name}: pooled mae={pm['mae']:.3f}  poisson_dev={pm['poisson_deviance']:.3f}")
    return results


if __name__ == "__main__":
    main()
