"""
Distance-aware order-preservation metrics for INTRA-module order only
(inter-module was checked separately and found to be pooled-null, ~0 tau --
not revisited here). Extends order_preservation.py's plain Kendall's tau-a
with two distance-sensitive alternatives, computed for both the ground
truth and the Hungarian-predicted (threshold=0.15) edge sets:

1. Distance-weighted Kendall's tau: same concordant/discordant pooling as
   before, but each pair's contribution is weighted by
   log(1 + |order(j1) - order(j2)|) instead of a flat +-1 -- a swap between
   two adjacent declarations (|delta|=1) barely moves the needle; a swap
   between a theorem and a distant corollary (|delta| large) counts much
   more. Log-damped so one huge-distance pair in a big module doesn't
   single-handedly dominate the pooled total. Still normalized to [-1, 1]
   by construction (weighted sum of +-1-signed contributions, divided by
   the weighted total).

2. Spearman's rho, pooled properly across modules via Fisher z-transform
   (the statistically correct way to combine correlation coefficients from
   many differently-sized independent groups -- naively concatenating all
   modules' ranks together would compare ranks computed on different
   scales as if they were one sequence, which is wrong). Per-module rho
   uses within-module dense ranks of both order and nl_pos (only among that
   module's own assigned edges), requires >=3 points to be meaningful.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import math
from collections import defaultdict
from itertools import combinations

import numpy as np
import pickle
from scipy.stats import rankdata, spearmanr

from hungarian_match_a import hungarian_assign
from npz_io import PROJECTS, REPO_ROOT
from order_preservation import project_data

THRESHOLD = 0.15


def distance_weighted_tau(edges, nl_positions, lean_module, order_ranks, lean_keys):
    by_module = defaultdict(list)
    for i, j in edges:
        pos = nl_positions.get(i)
        if pos is None:
            continue
        key = lean_keys[j]
        if key not in order_ranks:
            continue
        by_module[lean_module[j]].append((order_ranks[key], pos))

    weighted_c = weighted_d = 0.0
    for module, pts in by_module.items():
        for (o1, p1), (o2, p2) in combinations(pts, 2):
            if o1 == o2 or p1 == p2:
                continue
            weight = math.log1p(abs(o1 - o2))
            if (o1 < o2) == (p1 < p2):
                weighted_c += weight
            else:
                weighted_d += weight
    tau_w = (weighted_c - weighted_d) / (weighted_c + weighted_d) if (weighted_c + weighted_d) else float("nan")
    return tau_w, weighted_c, weighted_d


def pooled_spearman(edges, nl_positions, lean_module, order_ranks, lean_keys):
    by_module = defaultdict(list)
    for i, j in edges:
        pos = nl_positions.get(i)
        if pos is None:
            continue
        key = lean_keys[j]
        if key not in order_ranks:
            continue
        by_module[lean_module[j]].append((order_ranks[key], pos))

    z_sum, weight_sum, n_modules_used = 0.0, 0.0, 0
    for module, pts in by_module.items():
        if len(pts) < 3:
            continue
        orders = [p[0] for p in pts]
        positions = [p[1] for p in pts]
        if len(set(orders)) < 2 or len(set(positions)) < 2:
            continue
        rho, _ = spearmanr(orders, positions)
        if np.isnan(rho) or abs(rho) >= 1.0:
            rho = np.clip(rho, -0.9999, 0.9999)
        n = len(pts)
        w = n - 3
        z_sum += w * np.arctanh(rho)
        weight_sum += w
        n_modules_used += 1
    if weight_sum <= 0:
        return float("nan"), 0
    pooled_rho = np.tanh(z_sum / weight_sum)
    return float(pooled_rho), n_modules_used


def main():
    with open(REPO_ROOT / "formalizes_gbm_v2" / "hungarian_cache.pkl", "rb") as f:
        cache = pickle.load(f)

    agg = {"true": {"wc": 0.0, "wd": 0.0}, "pred": {"wc": 0.0, "wd": 0.0}}
    all_rho_true, all_rho_pred = [], []

    for project in PROJECTS:
        _, nl_positions, lean_module, order_ranks, lean_keys, coverage, d = project_data(project)
        truth = d["truth"]
        true_edges = [(i, int(j)) for i, matches in enumerate(truth) for j in matches]
        prob_matrix, _ = cache[project]
        pred_edges = list(hungarian_assign(prob_matrix, threshold=THRESHOLD).items())

        tau_w_true, wc_t, wd_t = distance_weighted_tau(true_edges, nl_positions, lean_module, order_ranks, lean_keys)
        tau_w_pred, wc_p, wd_p = distance_weighted_tau(pred_edges, nl_positions, lean_module, order_ranks, lean_keys)
        agg["true"]["wc"] += wc_t; agg["true"]["wd"] += wd_t
        agg["pred"]["wc"] += wc_p; agg["pred"]["wd"] += wd_p

        rho_true, nm_true = pooled_spearman(true_edges, nl_positions, lean_module, order_ranks, lean_keys)
        rho_pred, nm_pred = pooled_spearman(pred_edges, nl_positions, lean_module, order_ranks, lean_keys)
        all_rho_true.append((rho_true, nm_true))
        all_rho_pred.append((rho_pred, nm_pred))

        print(f"{project:20s} weighted_tau: true={tau_w_true:+.4f} pred={tau_w_pred:+.4f}   "
              f"spearman_rho: true={rho_true:+.4f} (n_mod={nm_true}) pred={rho_pred:+.4f} (n_mod={nm_pred})")

    pooled_tau_true = (agg["true"]["wc"] - agg["true"]["wd"]) / (agg["true"]["wc"] + agg["true"]["wd"])
    pooled_tau_pred = (agg["pred"]["wc"] - agg["pred"]["wd"]) / (agg["pred"]["wc"] + agg["pred"]["wd"])
    print(f"\n{'POOLED weighted tau':20s} true={pooled_tau_true:+.4f}  pred={pooled_tau_pred:+.4f}")
    print("(plain, unweighted tau for reference: true=+0.8160  pred=+0.7220)")


if __name__ == "__main__":
    main()
