"""
End-to-end comparison of the two ways to grant a second Hungarian slot,
using the joint model (A's gap/runner-up score + B's raw order_proximity +
category D's text features) to decide WHICH rows get one:

  GREEDY:    append (row, Y_i) directly to the primary assignment's edges
             for every row whose joint-model score clears the threshold.
             No collision check -- two different rows could both claim the
             same Y_i.
  RIGOROUS:  restrict to flagged rows and to real Lean columns not already
             claimed by ANY row's primary assignment, then run a second,
             smaller linear_sum_assignment over exactly that pool -- fully
             collision-safe, at the cost of a second (cheap) solve.

Both are compared against PRIMARY-ONLY (today's production behavior, no
second slot at all) on the same pooled precision/recall/F1/edit-distance
metrics evaluate_project() reports, across multiple thresholds to see how
the two approaches diverge as more rows get flagged.

Usage: python second_slot_e2e_compare.py
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import gbm_common as gc
from dense_features_a import compute_dense_features
from hard_gates import gated_lean_mask, gated_nl_mask
from hungarian_match_a import DATA_DIR, NULL_THRESHOLD_PROB, hungarian_assign, score_dense_matrix, train_fold_model
from npz_io import PROJECTS, load_npz

JOINT_FEATURE_COLS = [
    'a_score_y', 'a_score_x', 'a_gap_xy', 'b_score', 'b_dep_cosine', 'b_order_proximity', 'b_proof_parity',
    'n_labels_any', 'n_items', 'n_list_markers', 'n_env_any', 'nested_numbered_label_count', 'nl_length',
    'n_commas', 'title_word_count', 'n_and_conj', 'fanin', 'has_ordinal_claim', 'has_similarly', 'proof_length',
]
JOINT_MONOTONE = {c: 1 for c in JOINT_FEATURE_COLS}
JOINT_MONOTONE['a_gap_xy'] = -1
JOINT_MONOTONE['b_order_proximity'] = 0  # not obviously monotone on its own once combined
JOINT_MONOTONE['a_score_x'] = 0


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
    col_pos = {c: k for k, c in enumerate(available)}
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


def main():
    joint_df = pd.read_csv(DATA_DIR / "second_slot_joint.csv")
    for c in JOINT_FEATURE_COLS:
        if joint_df[c].isnull().any():
            joint_df[c] = joint_df[c].fillna(joint_df[c].median())
    from train_gbm_models import add_balanced_weights
    joint_df["sample_weight"] = add_balanced_weights(joint_df, "is_true_second", "database", "classification")

    preds = np.full(len(joint_df), np.nan)
    for held_out in sorted(joint_df["database"].unique()):
        train_mask = (joint_df["database"] != held_out).to_numpy()
        test_mask = (joint_df["database"] == held_out).to_numpy()
        train_df = joint_df.loc[train_mask]
        test_df = joint_df.loc[test_mask]
        model, calibrator = gc.fit_model(
            train_df, JOINT_FEATURE_COLS, "is_true_second", "classification",
            weight_col="sample_weight", monotone_map=JOINT_MONOTONE,
        )
        pred, _ = gc.predict(model, calibrator, test_df, JOINT_FEATURE_COLS, "classification")
        preds[test_mask] = pred
    joint_df["joint_score"] = preds

    per_project_cache = {}
    for project in PROJECTS:
        model_a, calibrator_a, feature_cols_a = train_fold_model(pd.read_csv(DATA_DIR / "category_a.csv"), project)
        features, dense_cols, lean_name = compute_dense_features(project)
        prob_matrix = score_dense_matrix(model_a, calibrator_a, feature_cols_a, features)
        d = load_npz(project)
        nl_gate = gated_nl_mask(d["nl_kind"])
        lean_gate = gated_lean_mask(lean_name, d["lean_kind"])
        assignment = hungarian_assign(prob_matrix, nl_gate=nl_gate, lean_gate=lean_gate)
        truth = d["truth"]
        per_project_cache[project] = (prob_matrix, assignment, truth, len(lean_name), nl_gate, lean_gate)

    def eval_edges(pred_edges_by_project):
        tp = fp = fn = n_pred = n_true = 0
        for project, pred_edges in pred_edges_by_project.items():
            _, _, truth, _, _, _ = per_project_cache[project]
            true_edges = {(i, int(j)) for i, matches in enumerate(truth) for j in matches}
            tp += len(pred_edges & true_edges)
            fp += len(pred_edges - true_edges)
            fn += len(true_edges - pred_edges)
            n_pred += len(pred_edges)
            n_true += len(true_edges)
        precision = tp / n_pred if n_pred else float("nan")
        recall = tp / n_true if n_true else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        return dict(tp=tp, fp=fp, fn=fn, n_pred=n_pred, n_true=n_true, precision=precision, recall=recall, f1=f1)

    primary_edges_by_project = {}
    for project in PROJECTS:
        _, assignment, _, _, _, _ = per_project_cache[project]
        primary_edges_by_project[project] = set(assignment.items())

    print("=== PRIMARY-ONLY (baseline, no second slot) ===")
    r = eval_edges(primary_edges_by_project)
    print(f"  tp={r['tp']} fp={r['fp']} fn={r['fn']} precision={r['precision']:.4f} recall={r['recall']:.4f} f1={r['f1']:.4f}\n")

    for threshold in [0.05, 0.10, 0.20, 0.30, 0.50]:
        flagged = joint_df[joint_df["joint_score"] > threshold]
        n_flagged = len(flagged)

        greedy_edges_by_project = {}
        for project in PROJECTS:
            _, _, _, _, nl_gate, lean_gate = per_project_cache[project]
            proj_flagged = flagged[flagged["database"] == project]
            secondary = {
                (int(row.nl_row), int(row.y_j)) for row in proj_flagged.itertuples()
                if not nl_gate[int(row.nl_row)] and not lean_gate[int(row.y_j)]
            }
            greedy_edges_by_project[project] = primary_edges_by_project[project] | secondary

        rigorous_edges_by_project = {}
        n_collisions_avoided = 0
        for project in PROJECTS:
            prob_matrix, assignment, truth, n_lean, nl_gate, lean_gate = per_project_cache[project]
            proj_flagged = flagged[flagged["database"] == project]
            used_columns = set(assignment.values())
            second_pass = rigorous_second_pass(
                proj_flagged, prob_matrix, used_columns, n_lean, NULL_THRESHOLD_PROB,
                nl_gate=nl_gate, lean_gate=lean_gate,
            )
            greedy_secondary = {
                (int(row.nl_row), int(row.y_j)) for row in proj_flagged.itertuples()
                if not nl_gate[int(row.nl_row)] and not lean_gate[int(row.y_j)]
            }
            rigorous_secondary = set(second_pass.items())
            n_collisions_avoided += len(greedy_secondary - rigorous_secondary)
            rigorous_edges_by_project[project] = primary_edges_by_project[project] | rigorous_secondary

        print(f"=== threshold={threshold}  n_flagged_pooled={n_flagged}  (greedy-vs-rigorous edge diffs: {n_collisions_avoided}) ===")
        rg = eval_edges(greedy_edges_by_project)
        rr = eval_edges(rigorous_edges_by_project)
        print(f"  GREEDY:    tp={rg['tp']:4d} fp={rg['fp']:4d} fn={rg['fn']:4d} precision={rg['precision']:.4f} recall={rg['recall']:.4f} f1={rg['f1']:.4f}")
        print(f"  RIGOROUS:  tp={rr['tp']:4d} fp={rr['fp']:4d} fn={rr['fn']:4d} precision={rr['precision']:.4f} recall={rr['recall']:.4f} f1={rr['f1']:.4f}")
        print()


if __name__ == "__main__":
    main()
