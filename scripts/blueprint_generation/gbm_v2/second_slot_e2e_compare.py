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

Both are compared against PRIMARY-ONLY (the pre-second-slot baseline --
production now runs RIGOROUS by default, see hungarian_match_a.main()) on
the same pooled precision/recall/F1/edit-distance metrics
evaluate_project() reports, across multiple thresholds to see how the two
approaches diverge as more rows get flagged.

Usage: python second_slot_e2e_compare.py
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import pandas as pd

from dense_features_a import compute_dense_features
from hard_gates import gated_lean_mask, gated_nl_mask
from hungarian_match_a import DATA_DIR, NULL_THRESHOLD_PROB, hungarian_assign, score_dense_matrix, train_fold_model
from npz_io import PROJECTS, load_npz
from nested_lopo import NestedLOPO
from second_slot_common import rigorous_second_pass


def main():
    joint_df = NestedLOPO(verbose=False).lopo_joint_table()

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

    print("=== PRIMARY-ONLY (pre-second-slot baseline, for comparison) ===")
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
