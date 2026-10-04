"""
Shared leave-one-project-out (LOPO) training/evaluation harness for the five
FORMALIZES-signal GBM models -- categories A/B/D/E/F in
notes/nl_fl_signal_inventory.md, each built by its own build_features_*.py
and trained by train_gbm_models.py.

Why LOPO instead of the pooled random split the older formalizes_pair_model
models use (see scripts/lean/pairwise_common.py): a random split pools all 6
projects together, so a model can score well by picking up on something
idiosyncratic to one project's naming/blueprint style, since that project's
rows appear in both train and test. LOPO (train on 5 projects, test on the
6th, six times) directly measures "does this transfer to a blueprint/library
the model never saw," which is the generalization question that actually
matters here. The cost: some categories have very few positives in some
projects (e.g. flt has 2 multiplicity examples total), so a handful of folds
will be reported as "insufficient data" rather than a misleading number --
see `evaluate_fold` below.

Two task types:
  - "classification": XGBClassifier (binary:logistic). Reports ROC-AUC and
    PR-AUC (ranking quality) plus Brier score of a calibrated probability
    (isotonic regression fit on a validation slice carved out of the
    training projects) -- so the output is usable as an actual confidence
    weight downstream, not just a value that happens to rank correctly.
  - "poisson": XGBRegressor (count:poisson). Reports MAE and mean Poisson
    deviance against the true count, since the target (category D) is an
    expected count, not a class.

Overfitting controls (DEFAULT_XGB_PARAMS) are centralized here rather than
re-tuned per category, given how small these datasets are: shallow trees
(max_depth), a real per-leaf sample-count floor (min_child_weight), row/
column subsampling, L2 leaf regularization, and early stopping against a
validation split carved out of the *training* projects only -- the held-out
project's data never touches model selection, only final scoring.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_poisson_deviance,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier, XGBRegressor

SEED = 0
MIN_POSITIVES_FOR_AUC = 5
MIN_NEGATIVES_FOR_AUC = 5

# Shallow by design -- these datasets range from ~200 to ~60k rows, several
# projects contribute only a few dozen positives, and max_depth=3 with
# min_child_weight=10 keeps any single tree from carving out a leaf that
# fits one project's quirk. Tuned once, applied uniformly across categories,
# rather than re-tuned per model to fit each dataset's own held-out split
# (a form of leakage in itself given how small these are).
DEFAULT_XGB_PARAMS = dict(
    max_depth=3,
    min_child_weight=10,
    learning_rate=0.05,
    n_estimators=500,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=2.0,
    reg_alpha=0.5,
    random_state=SEED,
    n_jobs=-1,
)


def lopo_folds(df: pd.DataFrame, group_col: str):
    """Yield (train_df, test_df, held_out_group) for each distinct value of
    group_col, holding out all rows for that group as the test set."""
    for group in sorted(df[group_col].unique()):
        test_mask = df[group_col] == group
        yield df.loc[~test_mask].reset_index(drop=True), df.loc[test_mask].reset_index(drop=True), group


def _inner_train_val_split(train_df, label_col, task, seed=SEED):
    stratify = train_df[label_col] if task == "classification" else None
    try:
        return train_test_split(
            train_df, test_size=0.15, random_state=seed, stratify=stratify
        )
    except ValueError:
        # too few positives in the training pool to stratify a 0.15 slice
        return train_test_split(train_df, test_size=0.15, random_state=seed)


def _monotone_tuple(feature_cols, monotone_map):
    if not monotone_map:
        return None
    return tuple(monotone_map.get(c, 0) for c in feature_cols)


def fit_model(train_df, feature_cols, label_col, task, weight_col=None, monotone_map=None):
    """Fits on an inner train/val split of train_df (early stopping on val,
    never on the LOPO held-out project), and for classification also fits an
    isotonic calibrator on that same val slice. Returns (model, calibrator)
    -- calibrator is None for the poisson task."""
    inner_train, inner_val = _inner_train_val_split(train_df, label_col, task)
    X_tr, y_tr = inner_train[feature_cols], inner_train[label_col]
    X_val, y_val = inner_val[feature_cols], inner_val[label_col]
    w_tr = inner_train[weight_col] if weight_col else None
    monotone_constraints = _monotone_tuple(feature_cols, monotone_map)

    if task == "classification":
        model = XGBClassifier(
            **DEFAULT_XGB_PARAMS,
            objective="binary:logistic",
            eval_metric="aucpr",
            early_stopping_rounds=30,
            monotone_constraints=monotone_constraints,
        )
        model.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_val, y_val)], verbose=False)
        raw_val_proba = model.predict_proba(X_val)[:, 1]
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrator.fit(raw_val_proba, y_val)
        return model, calibrator

    if task == "poisson":
        model = XGBRegressor(
            **DEFAULT_XGB_PARAMS,
            objective="count:poisson",
            eval_metric="poisson-nloglik",
            early_stopping_rounds=30,
            monotone_constraints=monotone_constraints,
        )
        model.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_val, y_val)], verbose=False)
        return model, None

    raise ValueError(f"unknown task {task!r}")


def predict(model, calibrator, test_df, feature_cols, task):
    X_test = test_df[feature_cols]
    if task == "classification":
        raw = model.predict_proba(X_test)[:, 1]
        return calibrator.predict(raw), raw
    return model.predict(X_test), None


def evaluate_fold(y_true, calibrated_pred, raw_pred, task):
    """Returns a dict of metrics, or {"insufficient_data": True} if the fold
    can't support a reliable estimate (too few positives/negatives for AUC,
    or too few rows at all for poisson)."""
    n = len(y_true)
    if task == "classification":
        n_pos = int(np.sum(y_true == 1))
        n_neg = n - n_pos
        if n_pos < MIN_POSITIVES_FOR_AUC or n_neg < MIN_NEGATIVES_FOR_AUC:
            return {"insufficient_data": True, "n": n, "n_pos": n_pos, "n_neg": n_neg}
        return {
            "insufficient_data": False,
            "n": n,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "roc_auc": roc_auc_score(y_true, raw_pred),
            "pr_auc": average_precision_score(y_true, raw_pred),
            "brier": brier_score_loss(y_true, calibrated_pred),
        }

    if n < 5:
        return {"insufficient_data": True, "n": n}
    return {
        "insufficient_data": False,
        "n": n,
        "mae": mean_absolute_error(y_true, calibrated_pred),
        "poisson_deviance": mean_poisson_deviance(
            np.clip(y_true, 1e-6, None), np.clip(calibrated_pred, 1e-6, None)
        ),
        "mean_true": float(np.mean(y_true)),
        "mean_pred": float(np.mean(calibrated_pred)),
    }


def run_lopo_cv(df, feature_cols, label_col, group_col, task, weight_col=None, monotone_map=None, weight_fn=None):
    """Runs the full LOPO loop and returns (fold_results: dict[group, metrics],
    pooled_predictions: DataFrame with columns [group_col, label_col, 'pred',
    'raw_pred']) for computing a pooled metric across all folds' held-out
    rows afterward. weight_fn(train_df) -> weights, if given, recomputes
    weight_col on each fold's training rows, so the held-out project never
    enters the weighting."""
    fold_results = {}
    pooled_rows = []
    for train_df, test_df, held_out in lopo_folds(df, group_col):
        if weight_fn is not None:
            train_df = train_df.copy()
            train_df[weight_col] = weight_fn(train_df)
        model, calibrator = fit_model(train_df, feature_cols, label_col, task, weight_col, monotone_map)
        pred, raw_pred = predict(model, calibrator, test_df, feature_cols, task)
        y_true = test_df[label_col].to_numpy()
        fold_results[held_out] = evaluate_fold(y_true, pred, raw_pred, task)
        pooled_rows.append(pd.DataFrame({
            group_col: held_out,
            label_col: y_true,
            "pred": pred,
            "raw_pred": raw_pred if raw_pred is not None else pred,
        }))
    pooled = pd.concat(pooled_rows, ignore_index=True)
    return fold_results, pooled


def pooled_metrics(pooled_df, label_col, task):
    y_true = pooled_df[label_col].to_numpy()
    if task == "classification":
        return {
            "roc_auc": roc_auc_score(y_true, pooled_df["raw_pred"]),
            "pr_auc": average_precision_score(y_true, pooled_df["raw_pred"]),
            "brier": brier_score_loss(y_true, pooled_df["pred"]),
            "n": len(pooled_df),
            "n_pos": int(np.sum(y_true == 1)),
        }
    return {
        "mae": mean_absolute_error(y_true, pooled_df["pred"]),
        "poisson_deviance": mean_poisson_deviance(
            np.clip(y_true, 1e-6, None), np.clip(pooled_df["pred"], 1e-6, None)
        ),
        "n": len(pooled_df),
        "mean_true": float(np.mean(y_true)),
        "mean_pred": float(np.mean(pooled_df["pred"])),
    }


def fit_final_model(df, feature_cols, label_col, task, weight_col=None, monotone_map=None):
    """Fits one final model on ALL projects pooled (early-stopping val slice
    carved out the same way as each LOPO fold) -- this is the model you'd
    actually ship, once LOPO has already told you how well this feature set
    generalizes. Returns (model, calibrator, feature_importances Series)."""
    model, calibrator = fit_model(df, feature_cols, label_col, task, weight_col, monotone_map)
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    return model, calibrator, importances


def print_report(category_name, fold_results, pooled, label_col, task, group_col="database"):
    print(f"\n{'=' * 70}\n{category_name}\n{'=' * 70}")
    for group, m in fold_results.items():
        if m["insufficient_data"]:
            print(f"  {group:20s}  insufficient data (n={m['n']})")
        elif task == "classification":
            print(
                f"  {group:20s}  n={m['n']:5d}  pos={m['n_pos']:4d}  "
                f"roc_auc={m['roc_auc']:.4f}  pr_auc={m['pr_auc']:.4f}  brier={m['brier']:.4f}"
            )
        else:
            print(
                f"  {group:20s}  n={m['n']:5d}  mae={m['mae']:.3f}  "
                f"poisson_dev={m['poisson_deviance']:.3f}  mean_true={m['mean_true']:.2f}  mean_pred={m['mean_pred']:.2f}"
            )
    pm = pooled_metrics(pooled, label_col, task)
    if task == "classification":
        print(
            f"  {'POOLED':20s}  n={pm['n']:5d}  pos={pm['n_pos']:4d}  "
            f"roc_auc={pm['roc_auc']:.4f}  pr_auc={pm['pr_auc']:.4f}  brier={pm['brier']:.4f}"
        )
    else:
        print(
            f"  {'POOLED':20s}  n={pm['n']:5d}  mae={pm['mae']:.3f}  "
            f"poisson_dev={pm['poisson_deviance']:.3f}  mean_true={pm['mean_true']:.2f}  mean_pred={pm['mean_pred']:.2f}"
        )
    return pm
