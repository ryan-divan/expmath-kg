"""
Per-axis precision/recall breakdown for T_ACCEPT and T_REJECT, decoupled
from each other and reported independently -- unlike ../gbm_v2/
triage_pipeline_oracle.py's sweep, which only reports (t_accept, t_reject)
pairs. K is fixed at config.TOP_K throughout (varying K is a separate
question from where to place either threshold).

Same full-scope methodology as score_and_triage.py: every NL row's top-K
candidates are pooled across all 6 projects (not just rows with a true
match -- see score_and_triage.py's README section on the scope gap in the
older oracle sweep), then:

  - accept axis: for each candidate threshold t, of every top-K candidate
    scoring >= t, what fraction is a true edge (accept_precision), and
    what fraction of ALL true edges does that alone recover for free
    (recall_captured_free)?
  - reject axis: for each candidate threshold t, of every top-K candidate
    scoring <= t, what fraction is *actually* a true edge you'd be
    throwing away (reject_true_loss_rate = 1 - reject_precision), and
    what fraction of ALL true edges does that cost (recall_lost)?

    python threshold_breakdown.py
"""
from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent / "scripts" / "blueprint_generation"))
import _pathsetup  # noqa: F401

import numpy as np
import pandas as pd

import config
from dense_features_a import compute_dense_features
from hungarian_match_a import score_dense_matrix, train_fold_model
from npz_io import PROJECTS, load_npz

ACCEPT_THRESHOLDS = [0.99, 0.98, 0.97, 0.95, 0.93, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50]
REJECT_THRESHOLDS = [0.30, 0.20, 0.15, 0.10, 0.07, 0.05, 0.03, 0.02, 0.01, 0.005, 0.001]


def top_k_scores(prob_matrix, k):
    n_nl, n_lean = prob_matrix.shape
    k_eff = min(k, n_lean)
    idx = np.argpartition(-prob_matrix, kth=k_eff - 1, axis=1)[:, :k_eff]
    vals = np.take_along_axis(prob_matrix, idx, axis=1)
    return idx, vals


def collect_pooled_candidates():
    """Every (score, is_true) pair across every project's top-K, as plain
    Python floats/bools -- see score_and_triage.py's docstring on why
    numpy.float32 scalars must not be compared directly against Python
    float thresholds (NEP 50 silently downcasts the threshold instead of
    widening the score, corrupting comparisons right at calibration
    plateaus)."""
    base_df = pd.read_csv(config.CATEGORY_A_CSV)
    scores, is_true_flags = [], []
    n_true_edges = 0
    for project in PROJECTS:
        print(f"scoring {project} ...")
        model, calibrator, feature_cols = train_fold_model(base_df, project)
        features, dense_cols, lean_name = compute_dense_features(project)
        assert dense_cols == feature_cols, (dense_cols, feature_cols)
        prob_matrix = score_dense_matrix(model, calibrator, feature_cols, features)
        truth = load_npz(project)["truth"]

        idx, vals = top_k_scores(prob_matrix, config.TOP_K)
        for i in range(prob_matrix.shape[0]):
            true_set = {int(j) for j in truth[i]}
            n_true_edges += len(true_set)
            for j, p in zip(idx[i].tolist(), vals[i].tolist()):
                scores.append(p)
                is_true_flags.append(j in true_set)

    return np.array(scores, dtype=np.float64), np.array(is_true_flags, dtype=bool), n_true_edges


def accept_breakdown(scores, is_true, n_true_edges):
    rows = []
    for t in ACCEPT_THRESHOLDS:
        mask = scores >= t
        n = int(mask.sum())
        tp = int((mask & is_true).sum())
        fp = n - tp
        rows.append({
            "t_accept": t, "n_accepted": n, "accept_tp": tp, "accept_fp": fp,
            "accept_precision": tp / n if n else float("nan"),
            "recall_captured_free": tp / n_true_edges,
        })
    return pd.DataFrame(rows)


def reject_breakdown(scores, is_true, n_true_edges):
    rows = []
    for t in REJECT_THRESHOLDS:
        mask = scores <= t
        n = int(mask.sum())
        true_loss = int((mask & is_true).sum())
        rows.append({
            "t_reject": t, "n_rejected": n, "reject_true_loss": true_loss,
            "reject_precision": 1 - true_loss / n if n else float("nan"),
            "recall_lost": true_loss / n_true_edges,
        })
    return pd.DataFrame(rows)


def main():
    scores, is_true, n_true_edges = collect_pooled_candidates()
    print(f"\npooled top-{config.TOP_K} candidates: {len(scores)}  true_edges_in_pool: {int(is_true.sum())}  "
          f"n_true_edges_total: {n_true_edges}\n")

    accept_df = accept_breakdown(scores, is_true, n_true_edges)
    print("ACCEPT axis (t_reject irrelevant -- precision/recall of the accept tier alone):")
    print(accept_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    accept_df.to_csv(config.DATA_DIR / "accept_threshold_breakdown.csv", index=False)

    reject_df = reject_breakdown(scores, is_true, n_true_edges)
    print("\nREJECT axis (t_accept irrelevant -- precision/recall cost of the reject tier alone):")
    print(reject_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    reject_df.to_csv(config.DATA_DIR / "reject_threshold_breakdown.csv", index=False)


if __name__ == "__main__":
    main()
