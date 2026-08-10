"""
Diagnostic for whether the fixed TOP_K=10 cutoff is truncating the gray
zone. compute_dense_features already scores every (NL, Lean) pair in the
project -- top-K was only ever a call-volume/prompt-size control, never a
modeling necessity -- so it's cheap to check what dropping the cap
entirely (send every candidate scoring in (T_REJECT, T_ACCEPT), regardless
of rank) would actually buy, per the 2026-08-09 question.

Reports, pooled over all 6 projects at the current TOP_K/T_ACCEPT/T_REJECT:
  1. What fraction of NL rows have their rank-10 (last top-K) candidate
     still in the gray zone -- a live sign the cutoff bit before the row's
     plausible candidates ran out.
  2. How many EXTRA gray-zone candidate slots would appear beyond rank 10
     if the cap were dropped, and how many of those extra slots are true
     edges (recall this pipeline is currently losing to ceiling_miss).
  3. Where the current "ceiling miss" true edges (true edges not in the
     top 10 at all) actually sit relative to the two thresholds -- this is
     the number that tells you how much of the recall ceiling is fixable
     by going dynamic-K versus a genuine "GBM-A scored it too low no
     matter the rank" problem.

    python dynamic_k_analysis.py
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


def analyze_project(prob_matrix, truth, k, t_accept, t_reject):
    n_nl, n_lean = prob_matrix.shape
    k_eff = min(k, n_lean)

    n_rows_rank_k_gray = 0
    n_rows_considered = 0
    extra_gray_slots = 0
    extra_gray_true_edges = 0
    ceiling_miss_above_accept = 0
    ceiling_miss_gray = 0
    ceiling_miss_below_reject = 0

    for i in range(n_nl):
        row = prob_matrix[i].astype(np.float64)
        true_set = {int(j) for j in truth[i]}

        order = np.argsort(-row)
        top_k_idx = set(order[:k_eff].tolist())

        if n_lean >= k:
            n_rows_considered += 1
            rank_k_score = float(row[order[k_eff - 1]])
            if t_reject < rank_k_score < t_accept:
                n_rows_rank_k_gray += 1

        # every candidate beyond rank K that would ALSO be gray under a
        # threshold-only (no-K) cutoff
        beyond_k_idx = order[k_eff:]
        beyond_k_scores = row[beyond_k_idx]
        gray_mask = (beyond_k_scores > t_reject) & (beyond_k_scores < t_accept)
        extra_gray_slots += int(gray_mask.sum())
        extra_gray_true_edges += sum(1 for j in beyond_k_idx[gray_mask].tolist() if j in true_set)

        # true edges this pipeline currently loses entirely because they're
        # not in the top K -- where would they actually land if scored
        # without a K cap?
        for j in true_set:
            if j not in top_k_idx:
                p = float(row[j])
                if p >= t_accept:
                    ceiling_miss_above_accept += 1
                elif p <= t_reject:
                    ceiling_miss_below_reject += 1
                else:
                    ceiling_miss_gray += 1

    return {
        "n_rows_considered": n_rows_considered,
        "n_rows_rank_k_gray": n_rows_rank_k_gray,
        "extra_gray_slots": extra_gray_slots,
        "extra_gray_true_edges": extra_gray_true_edges,
        "ceiling_miss_above_accept": ceiling_miss_above_accept,
        "ceiling_miss_gray": ceiling_miss_gray,
        "ceiling_miss_below_reject": ceiling_miss_below_reject,
    }


def main():
    base_df = pd.read_csv(config.CATEGORY_A_CSV)
    totals = None
    for project in PROJECTS:
        print(f"scoring {project} ...")
        model, calibrator, feature_cols = train_fold_model(base_df, project)
        features, dense_cols, lean_name = compute_dense_features(project)
        assert dense_cols == feature_cols, (dense_cols, feature_cols)
        prob_matrix = score_dense_matrix(model, calibrator, feature_cols, features)
        truth = load_npz(project)["truth"]

        r = analyze_project(prob_matrix, truth, config.TOP_K, config.T_ACCEPT, config.T_REJECT)
        print(f"  rank-{config.TOP_K} still gray: {r['n_rows_rank_k_gray']}/{r['n_rows_considered']} rows  "
              f"extra_gray_slots_beyond_k={r['extra_gray_slots']} (of which true edges: {r['extra_gray_true_edges']})  "
              f"ceiling_miss split: above_accept={r['ceiling_miss_above_accept']} "
              f"gray={r['ceiling_miss_gray']} below_reject={r['ceiling_miss_below_reject']}")
        if totals is None:
            totals = {k: 0 for k in r}
        for key in totals:
            totals[key] += r[key]

    print(f"\nTOTAL  rank-{config.TOP_K} still gray: {totals['n_rows_rank_k_gray']}/{totals['n_rows_considered']} rows "
          f"({totals['n_rows_rank_k_gray'] / totals['n_rows_considered']:.4f})")
    print(f"       extra gray-zone slots beyond rank {config.TOP_K}: {totals['extra_gray_slots']} "
          f"(of which true edges: {totals['extra_gray_true_edges']})")
    print(f"       current ceiling_miss true edges, if scored without a K cap, would land:")
    print(f"         >= T_ACCEPT ({config.T_ACCEPT}): {totals['ceiling_miss_above_accept']}  "
          f"(would auto-accept for free)")
    print(f"         gray zone:                     {totals['ceiling_miss_gray']}  "
          f"(rescued into an LLM call)")
    print(f"         <= T_REJECT ({config.T_REJECT}): {totals['ceiling_miss_below_reject']}  "
          f"(still lost -- genuinely low-scoring, not a K-cutoff artifact)")


if __name__ == "__main__":
    main()
