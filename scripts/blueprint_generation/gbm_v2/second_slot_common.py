"""Shared second-slot (joint model) logic used by both the production
pipeline (hungarian_match_a.py / nested_lopo.py) and the exploration tools
(second_slot_e2e_compare.py, threshold_sweep_heatmap.py). Split out to a
leaf module -- no dependency on hungarian_match_a.py -- so hungarian_match_a
can import this without a circular import.

The joint table is built per fold, never read from a frozen CSV: for one
project and one GBM-A score matrix (from a model that never saw that
project), every non-gated NL row gets one row here, describing its top-1
(x) and runner-up (y) Lean candidates. is_true_second = "y is a true match"
is the training label; it is only ever read for projects inside a fold's
training set.

Replaces formalizes_gbm_v2/second_slot_joint.csv, which (i) was frozen from
one old primary assignment, (ii) carried text features only on rows with a
recorded match, so the values encoded annotation status, and (iii) included
`fanin`, the in-degree of the blueprint \\uses{} graph -- not an allowed
signal. Its builder script was lost; nl_text_features.py documents how each
text feature was re-derived and how closely it reproduces the old values.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import build_features_b as fb
import gbm_common as gc
from lean_source_features import load_project_declarations
from nl_text_features import TEXT_FEATURE_COLS, project_text_features
from npz_io import REPO_ROOT, load_npz
from train_gbm_models import add_balanced_weights

DATA_DIR = REPO_ROOT / "formalizes_gbm_v2"

A_FEATURE_COLS = ['a_score_y', 'a_score_x', 'a_gap_xy']
B_FEATURE_COLS = ['b_score', 'b_dep_cosine', 'b_order_proximity', 'b_proof_parity']
JOINT_FEATURE_COLS = A_FEATURE_COLS + B_FEATURE_COLS + TEXT_FEATURE_COLS
JOINT_MONOTONE = {c: 1 for c in JOINT_FEATURE_COLS}
JOINT_MONOTONE['a_gap_xy'] = -1
JOINT_MONOTONE['b_order_proximity'] = 0  # not obviously monotone on its own once combined
JOINT_MONOTONE['a_score_x'] = 0


@lru_cache(maxsize=None)
def _category_b():
    return pd.read_csv(DATA_DIR / "category_b.csv")


@lru_cache(maxsize=None)
def fl_pair_context(project):
    """Per-project inputs to build_features_b.pair_features: extractor
    declarations, within-module order ranks, and npz column -> decl key."""
    d = load_npz(project)
    decls = load_project_declarations(project)
    order_ranks = fb.build_module_order_ranks(decls)
    keys = [(d["lean_module"][j], d["lean_name"][j]) for j in range(len(d["lean_name"]))]
    return decls, order_ranks, keys


def train_b_model(excluded):
    """GBM-B (FL-FL sibling) trained on category_b rows of every project not
    in `excluded`, with the balanced sample weights computed on that subset."""
    train_df = _category_b()
    train_df = train_df[~train_df["database"].isin(excluded)].copy()
    train_df["sample_weight"] = add_balanced_weights(train_df, "label", "database", "classification")
    return gc.fit_model(train_df, fb.NUMERIC_FEATURE_COLS, "label", "classification",
                        weight_col="sample_weight", monotone_map=fb.MONOTONE_MAP)


def build_joint_rows(project, prob_matrix, b_model, nl_gate=None, lean_gate=None):
    """One row per non-gated NL row: x = top-1 and y = runner-up non-gated
    Lean column under prob_matrix, with the A/B/text joint features and the
    is_true_second label (y is a true match for this row)."""
    n_nl, n_lean = prob_matrix.shape
    scores = np.array(prob_matrix, dtype=np.float64, copy=True)
    if lean_gate is not None:
        scores[:, lean_gate] = -np.inf
    rows = np.arange(n_nl) if nl_gate is None else np.flatnonzero(~nl_gate)
    top2 = np.argsort(-scores[rows], axis=1, kind="stable")[:, :2]
    x_j, y_j = top2[:, 0], top2[:, 1]
    a_x, a_y = scores[rows, x_j], scores[rows, y_j]

    decls, order_ranks, keys = fl_pair_context(project)
    pair = np.array([
        fb.pair_features(keys[x], keys[y], decls, order_ranks) if keys[x] in decls and keys[y] in decls
        else (0.0, 0.0, 0.0)
        for x, y in zip(x_j, y_j)
    ], dtype=np.float64).reshape(-1, 3)
    pair_df = pd.DataFrame(pair, columns=fb.NUMERIC_FEATURE_COLS)
    b_model_, b_calibrator = b_model
    b_score, _ = gc.predict(b_model_, b_calibrator, pair_df, fb.NUMERIC_FEATURE_COLS, "classification")

    truth = load_npz(project)["truth"]
    df = pd.DataFrame({
        "database": project, "nl_row": rows, "x_j": x_j, "y_j": y_j,
        "a_score_y": a_y, "a_score_x": a_x, "a_gap_xy": a_x - a_y,
        "b_score": b_score, "b_dep_cosine": pair[:, 0], "b_order_proximity": pair[:, 1],
        "b_proof_parity": pair[:, 2],
        "is_true_second": [int(int(y) in {int(c) for c in truth[i]}) for i, y in zip(rows, y_j)],
    })
    text = project_text_features(project).iloc[rows].reset_index(drop=True)
    return pd.concat([df, text], axis=1)


def train_joint_model(train_rows):
    """Joint GBM on joint rows of the fold's training projects only. Sample
    weights and NaN fill values are computed on those rows; returns
    (model, calibrator, fill_values)."""
    train_rows = train_rows.copy()
    fill = train_rows[JOINT_FEATURE_COLS].median()
    train_rows[JOINT_FEATURE_COLS] = train_rows[JOINT_FEATURE_COLS].fillna(fill)
    train_rows["sample_weight"] = add_balanced_weights(train_rows, "is_true_second", "database", "classification")
    model, calibrator = gc.fit_model(train_rows, JOINT_FEATURE_COLS, "is_true_second", "classification",
                                     weight_col="sample_weight", monotone_map=JOINT_MONOTONE)
    return model, calibrator, fill


def predict_joint(joint_model, rows):
    model, calibrator, fill = joint_model
    X = rows.copy()
    X[JOINT_FEATURE_COLS] = X[JOINT_FEATURE_COLS].fillna(fill)
    pred, _ = gc.predict(model, calibrator, X, JOINT_FEATURE_COLS, "classification")
    return pred


def rigorous_second_pass(flagged_df, prob_matrix, used_columns, n_lean, threshold, nl_gate=None, lean_gate=None):
    """nl_gate / lean_gate: same hard_gates.py masks hungarian_assign takes.
    A gated Lean column is excluded from `available` the same way an
    already-used column already is -- both make the column unreachable,
    which is the same effect a BIG_COST cell would have, just via this
    function's existing set-removal idiom rather than a cost-matrix edit.
    A gated NL row is dropped from flagged_df up front."""
    if nl_gate is not None and len(flagged_df):
        flagged_df = flagged_df[~flagged_df["nl_row"].map(lambda i: bool(nl_gate[i]))]
    gated_cols = set(np.flatnonzero(lean_gate).tolist()) if lean_gate is not None else set()
    available = sorted(set(range(n_lean)) - used_columns - gated_cols)
    if not flagged_df.shape[0] or not available:
        return {}
    n_flag = len(flagged_df)
    n_avail = len(available)
    cost_real = np.full((n_flag, n_avail), 1.0, dtype=np.float32)
    rows_idx = flagged_df["nl_row"].to_numpy()
    for r, nl_row in enumerate(rows_idx):
        cost_real[r, :] = 1.0 - prob_matrix[nl_row, available]
    null_block = np.full((n_flag, n_flag), 1000.0, dtype=np.float32)
    np.fill_diagonal(null_block, 1.0 - threshold)
    full_cost = np.concatenate([cost_real, null_block], axis=1)
    row_ind, col_ind = linear_sum_assignment(full_cost)
    result = {}
    for r, c in zip(row_ind, col_ind):
        if c < n_avail:
            result[int(rows_idx[r])] = available[c]
    return result
