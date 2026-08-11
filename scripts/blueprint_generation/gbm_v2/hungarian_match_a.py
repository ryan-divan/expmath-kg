"""
Global one-to-one NL<->FL matching via the Hungarian algorithm
(scipy.optimize.linear_sum_assignment), scored by the category A model, then
evaluated against the ground-truth blueprint FORMALIZES edges.

Design decisions:
  - Per-project scoring uses that project's LOPO fold model (trained on the
    other 5 projects), same as every other evaluation in this pipeline --
    the assignment is scored by a model that has never seen this project,
    not the pooled production model, so results reflect genuine
    generalization, not memorization.
  - Ground truth is `truth[i]` (npz-resolved, LOCAL matches only) per the
    request to ignore Mathlib -- Hungarian has no Mathlib column to assign
    to in the first place, so this is the only ground truth it could ever
    match against.
  - Abstention: Hungarian normally forces every NL row to receive SOME
    column, even if the right answer is "no local match." Fixed by giving
    each NL row its own private "null" column at a fixed cost (1 -
    threshold), reachable only by that row (cost is set very high for every
    other row) -- so a row only gets assigned to a real FL declaration if
    the model's calibrated probability clears `threshold`, otherwise it
    abstains.
  - Second slot: after the primary one-to-one assignment, a second GBM
    (the "joint" model in second_slot_common.py, combining GBM-A's
    gap/runner-up score with GBM-B's order_proximity and text features)
    flags NL rows whose runner-up Lean declaration looks like a genuine
    SECOND true match, not noise. Flagged rows get a second, collision-safe
    linear_sum_assignment (rigorous_second_pass) restricted to Lean columns
    no primary assignment has already claimed. This directly targets the
    structural recall ceiling below: a one-to-one primary assignment can
    never recover a multi-match NL row's second edge, so this is the
    intended way to claw that back, not an afterthought.
  - Threshold tuning: NULL_THRESHOLD_PROB (t_a, gates the primary
    assignment AND the second pass's own null-diagonal) and
    SECOND_SLOT_THRESHOLD_PROB (t_b, gates which rows get flagged for a
    second slot) are jointly grid-searched by
    threshold_sweep_heatmap.py over both thresholds at once, WITH the hard
    gates below applied (an earlier tuning pass predates the hard gates and
    is stale). Current values (t_a=0.10, t_b=0.10) are the pooled-F2-optimal
    cell on a 0.05-spaced grid -- F2, not F1, because an abstention step
    should weight recall over precision (a missed edge is silently absent;
    a wrong edge is usually visible and correctable downstream). Pooled
    F2=0.7597 vs. 0.7502 at the prior (t_a=0.15, no second slot) config --
    precision also rises, 0.6812 -> 0.7265, at essentially no recall cost
    (0.7696 -> 0.7685), since turning on the second slot at all was pure
    upside once the flagging threshold clears noise. See
    threshold_sweep_heatmap.py's module docstring and generated figures in
    formalizes_gbm_v2/ for the full (t_a, t_b) landscape and the F1-optimal
    alternative (t_a=0.10, t_b=0.35, F1=0.7664) if precision/recall balance
    ever needs to shift back.
  - Known structural mismatch, reported explicitly: ground truth allows an
    NL node to have MULTIPLE true local FL matches (category D's
    multiplicity), but a one-to-one assignment can award each NL row at
    most one edge -- so recall is structurally capped below 100% for every
    multi-match NL row regardless of model quality. Quantified below rather
    than silently absorbed into "the model missed it."

Edit distance definition: for two edge sets sharing the same, fixed node
set (no node insertions/deletions -- only edges differ), graph edit
distance reduces to the symmetric difference of edge sets: ED = |E_pred
\\ E_true| + |E_true \\ E_pred| = FP + FN. This is the standard reduction
used whenever GED is applied to two graphs on the same vertex set (see
e.g. the "edit distance = Hamming distance between adjacency structures"
special case), not a bespoke definition for this task.

Normalization: there is no single universal convention. Two are reported:
  - ED / |E_true| -- word-error-rate-style, edits per true edge relative to
    the reference graph's size. Directly answers "normalized to graph size"
    as asked, using the true edge count as the size reference (WER's
    convention: normalize by the reference length, not hypothesis length).
  - ED / (|E_true| + |E_pred|) = 1 - Dice(pred, true) -- the standard
    symmetric normalization for comparing two edge/set collections directly
    (closely related to Jaccard distance = ED / |E_true UNION E_pred|).
Both are reported since "usual" depends on which convention's framing you
want -- WER-style if the true graph is the fixed reference you're scoring
against, Dice/Jaccard-style if you want a symmetric similarity that
penalizes over- and under-prediction identically regardless of which side
you call "reference."
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import build_features_a as fa
import gbm_common as gc
from dense_features_a import KIND_PAIR_VALUES, compute_dense_features
from hard_gates import gated_lean_mask, gated_nl_mask
from npz_io import PROJECTS, REPO_ROOT, load_npz
from second_slot_common import compute_joint_scores, rigorous_second_pass
from train_gbm_models import add_balanced_weights, add_dummies

DATA_DIR = REPO_ROOT / "formalizes_gbm_v2"
NULL_THRESHOLD_PROB = 0.10
SECOND_SLOT_THRESHOLD_PROB = 0.10
BIG_COST = 1000.0


def train_fold_model(base_df, held_out_project):
    train_df = base_df[base_df["database"] != held_out_project].copy()
    train_df, dummy_cols = add_dummies(train_df, fa.CATEGORICAL_COLS)
    for value in KIND_PAIR_VALUES:
        col = f"kind_pair_{value}"
        if col not in train_df.columns:
            train_df[col] = 0
    feature_cols = fa.NUMERIC_FEATURE_COLS + [f"kind_pair_{v}" for v in KIND_PAIR_VALUES]
    monotone_map = dict(fa.MONOTONE_MAP)
    for v in KIND_PAIR_VALUES:
        monotone_map[f"kind_pair_{v}"] = 0
    train_df["sample_weight"] = add_balanced_weights(train_df, "label", "database", "classification")
    model, calibrator = gc.fit_model(train_df, feature_cols, "label", "classification", "sample_weight", monotone_map)
    return model, calibrator, feature_cols


def score_dense_matrix(model, calibrator, feature_cols, features):
    n_nl, n_lean = features["cos"].shape
    X = np.stack([features[c].ravel() for c in feature_cols], axis=1)
    raw = model.predict_proba(X)[:, 1]
    calibrated = calibrator.predict(raw)
    return calibrated.reshape(n_nl, n_lean)


def hungarian_assign(prob_matrix, threshold=NULL_THRESHOLD_PROB, nl_gate=None, lean_gate=None):
    """nl_gate / lean_gate: optional boolean masks (see hard_gates.py) marking
    NL rows / Lean columns empirically never a true match. Gated cells get
    BIG_COST -- the same sentinel already used to keep a row from stealing
    another row's null column -- so the abstention path (this row's own null
    column, cost 1-threshold) always wins over an impossible real edge,
    without changing the cost matrix's shape or the solver call."""
    n_nl, n_lean = prob_matrix.shape
    cost_real = 1.0 - prob_matrix
    if nl_gate is not None:
        cost_real[nl_gate, :] = BIG_COST
    if lean_gate is not None:
        cost_real[:, lean_gate] = BIG_COST
    null_block = np.full((n_nl, n_nl), BIG_COST, dtype=np.float32)
    np.fill_diagonal(null_block, 1.0 - threshold)
    full_cost = np.concatenate([cost_real, null_block], axis=1)
    row_ind, col_ind = linear_sum_assignment(full_cost)
    assignment = {}
    for i, c in zip(row_ind, col_ind):
        if c < n_lean:
            assignment[i] = c
    return assignment


def evaluate_project(project, pred_edges, truth):
    """pred_edges: the final (i, j) edge set to score -- primary assignment
    alone, or primary | second-slot grants, caller's choice."""
    true_edges = set()
    for i, matches in enumerate(truth):
        for j in matches:
            true_edges.add((i, int(j)))

    tp = len(pred_edges & true_edges)
    fp = len(pred_edges - true_edges)
    fn = len(true_edges - pred_edges)
    precision = tp / len(pred_edges) if pred_edges else float("nan")
    recall = tp / len(true_edges) if true_edges else float("nan")
    edit_distance = fp + fn

    n_nl = len(truth)
    multi_match_nl = sum(1 for matches in truth if len(matches) > 1)
    max_recoverable_edges = sum(1 for matches in truth if len(matches) >= 1)  # one-to-one ceiling: 1 per NL row

    return {
        "database": project,
        "n_nl": n_nl,
        "n_lean": None,
        "n_true_edges": len(true_edges),
        "n_pred_edges": len(pred_edges),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall,
        "edit_distance": edit_distance,
        "ed_norm_by_true_edges": edit_distance / len(true_edges) if true_edges else float("nan"),
        "ed_norm_by_dice": edit_distance / (len(true_edges) + len(pred_edges)) if (true_edges or pred_edges) else float("nan"),
        "ed_norm_by_n_nl": edit_distance / n_nl,
        "multi_match_nl_rows": multi_match_nl,
        "one_to_one_recall_ceiling": max_recoverable_edges / len(true_edges) if true_edges else float("nan"),
    }


def main():
    base_df = pd.read_csv(DATA_DIR / "category_a.csv")
    joint_df = compute_joint_scores()
    results = []
    for project in PROJECTS:
        model, calibrator, feature_cols = train_fold_model(base_df, project)
        features, dense_cols, lean_name = compute_dense_features(project)
        assert dense_cols == feature_cols, (dense_cols, feature_cols)
        prob_matrix = score_dense_matrix(model, calibrator, feature_cols, features)
        d = load_npz(project)
        nl_gate = gated_nl_mask(d["nl_kind"])
        lean_gate = gated_lean_mask(lean_name, d["lean_kind"])
        assignment = hungarian_assign(prob_matrix, nl_gate=nl_gate, lean_gate=lean_gate)

        proj_flagged = joint_df[(joint_df["database"] == project) & (joint_df["joint_score"] > SECOND_SLOT_THRESHOLD_PROB)]
        second_pass = rigorous_second_pass(
            proj_flagged, prob_matrix, set(assignment.values()), len(lean_name), NULL_THRESHOLD_PROB,
            nl_gate=nl_gate, lean_gate=lean_gate,
        )
        pred_edges = set(assignment.items()) | set(second_pass.items())

        truth = d["truth"]
        result = evaluate_project(project, pred_edges, truth)
        result["n_lean"] = len(lean_name)
        results.append(result)
        print(f"{project:20s} n_nl={result['n_nl']:5d} n_lean={result['n_lean']:5d} "
              f"true_edges={result['n_true_edges']:4d} pred_edges={result['n_pred_edges']:4d} "
              f"TP={result['tp']:4d} FP={result['fp']:4d} FN={result['fn']:4d} "
              f"precision={result['precision']:.4f} recall={result['recall']:.4f} "
              f"ED={result['edit_distance']:4d} ED/true={result['ed_norm_by_true_edges']:.4f} "
              f"ED/dice={result['ed_norm_by_dice']:.4f} ED/n_nl={result['ed_norm_by_n_nl']:.4f} "
              f"multi_match_rows={result['multi_match_nl_rows']} recall_ceiling={result['one_to_one_recall_ceiling']:.4f}")

    df = pd.DataFrame(results)
    totals = {
        "database": "POOLED",
        "n_nl": df["n_nl"].sum(), "n_lean": df["n_lean"].sum(),
        "n_true_edges": df["n_true_edges"].sum(), "n_pred_edges": df["n_pred_edges"].sum(),
        "tp": df["tp"].sum(), "fp": df["fp"].sum(), "fn": df["fn"].sum(),
    }
    totals["precision"] = totals["tp"] / totals["n_pred_edges"]
    totals["recall"] = totals["tp"] / totals["n_true_edges"]
    totals["edit_distance"] = totals["fp"] + totals["fn"]
    totals["ed_norm_by_true_edges"] = totals["edit_distance"] / totals["n_true_edges"]
    totals["ed_norm_by_dice"] = totals["edit_distance"] / (totals["n_true_edges"] + totals["n_pred_edges"])
    totals["ed_norm_by_n_nl"] = totals["edit_distance"] / totals["n_nl"]
    totals["multi_match_nl_rows"] = df["multi_match_nl_rows"].sum()
    totals["one_to_one_recall_ceiling"] = (df["n_true_edges"] * df["one_to_one_recall_ceiling"]).sum() / totals["n_true_edges"]
    print(f"\n{'POOLED':20s} n_nl={totals['n_nl']:5d} n_lean={totals['n_lean']:5d} "
          f"true_edges={totals['n_true_edges']:4d} pred_edges={totals['n_pred_edges']:4d} "
          f"TP={totals['tp']:4d} FP={totals['fp']:4d} FN={totals['fn']:4d} "
          f"precision={totals['precision']:.4f} recall={totals['recall']:.4f} "
          f"ED={totals['edit_distance']:4d} ED/true={totals['ed_norm_by_true_edges']:.4f} "
          f"ED/dice={totals['ed_norm_by_dice']:.4f} ED/n_nl={totals['ed_norm_by_n_nl']:.4f}")

    df.to_csv(DATA_DIR / "hungarian_match_results.csv", index=False)
    return df, totals


if __name__ == "__main__":
    main()
