"""Shared second-slot (joint model) logic used by both the production
pipeline (hungarian_match_a.py) and the exploration/comparison tools
(second_slot_e2e_compare.py, threshold_sweep_heatmap.py). Split out to a
leaf module -- no dependency on hungarian_match_a.py -- so hungarian_match_a
can import this without a circular import (it, in turn, is imported BY
hungarian_match_a for the second-slot step it now runs in production).
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import gbm_common as gc
from npz_io import REPO_ROOT
from train_gbm_models import add_balanced_weights

DATA_DIR = REPO_ROOT / "formalizes_gbm_v2"

JOINT_FEATURE_COLS = [
    'a_score_y', 'a_score_x', 'a_gap_xy', 'b_score', 'b_dep_cosine', 'b_order_proximity', 'b_proof_parity',
    'n_labels_any', 'n_items', 'n_list_markers', 'n_env_any', 'nested_numbered_label_count', 'nl_length',
    'n_commas', 'title_word_count', 'n_and_conj', 'fanin', 'has_ordinal_claim', 'has_similarly', 'proof_length',
]
JOINT_MONOTONE = {c: 1 for c in JOINT_FEATURE_COLS}
JOINT_MONOTONE['a_gap_xy'] = -1
JOINT_MONOTONE['b_order_proximity'] = 0  # not obviously monotone on its own once combined
JOINT_MONOTONE['a_score_x'] = 0


def compute_joint_scores():
    """LOPO-calibrated second-slot ("is this flagged row's runner-up actually
    a second true match?") probability, per row of second_slot_joint.csv."""
    joint_df = pd.read_csv(DATA_DIR / "second_slot_joint.csv")
    for c in JOINT_FEATURE_COLS:
        if joint_df[c].isnull().any():
            joint_df[c] = joint_df[c].fillna(joint_df[c].median())
    joint_df["sample_weight"] = add_balanced_weights(joint_df, "is_true_second", "database", "classification")

    preds = np.full(len(joint_df), np.nan)
    for held_out in sorted(joint_df["database"].unique()):
        train_mask = (joint_df["database"] != held_out).to_numpy()
        test_mask = (joint_df["database"] == held_out).to_numpy()
        model, calibrator = gc.fit_model(
            joint_df.loc[train_mask], JOINT_FEATURE_COLS, "is_true_second", "classification",
            weight_col="sample_weight", monotone_map=JOINT_MONOTONE,
        )
        pred, _ = gc.predict(model, calibrator, joint_df.loc[test_mask], JOINT_FEATURE_COLS, "classification")
        preds[test_mask] = pred
    joint_df["joint_score"] = preds
    return joint_df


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
