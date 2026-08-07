"""
Computes every order-preservation alternative discussed: Goodman-Kruskal's
gamma (what prior scripts in this session called "tau"), Kendall's tau-a,
Kendall's tau-b, a pooled Spearman's-footrule-based similarity, and
top-weighted tau (scipy.stats.weightedtau). Intra-module only, ground truth
and Hungarian-predicted (threshold=0.15, hard-gated) edges, same pooling
philosophy as everywhere else in this session: pool raw counts across all
modules/projects before taking a ratio, wherever the statistic allows it,
rather than averaging per-module ratios (which is what caused Spearman's
rho's small-sample inflation earlier).

gamma / tau-a / tau-b / footrule are all pooled via raw counts (robust to
small modules, same reason Kendall's C/D pooling was fine all along).
weightedtau is NOT decomposable into additive pairwise counts (it's a
per-sample correlation coefficient like rho), so it's computed per module
and combined via Fisher z-weighted averaging -- inherits the same
small-module discreteness caveat as Spearman's rho, flagged explicitly in
the output rather than presented at face value.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import math
import pickle
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import rankdata, weightedtau

from hungarian_match_a import hungarian_assign
from npz_io import PROJECTS, REPO_ROOT
from order_preservation import project_data


def collect_module_points(edges, nl_positions, lean_module, order_ranks, lean_keys):
    by_module = defaultdict(list)
    for i, j in edges:
        pos = nl_positions.get(i)
        if pos is None:
            continue
        key = lean_keys[j]
        if key not in order_ranks:
            continue
        by_module[lean_module[j]].append((order_ranks[key], pos))
    return by_module


def pooled_counts_and_footrule(by_module):
    """Single pass per module -> pooled n_c, n_d, n_1 (x-tie pairs), n_2
    (y-tie pairs), n_0 (all pairs), plus pooled footrule sum(|d_i|) and its
    theoretical max (sum of floor(n^2/2) per module)."""
    n_c = n_d = n_1 = n_2 = n_0 = 0
    footrule_sum = 0
    footrule_max = 0
    for module, pts in by_module.items():
        n = len(pts)
        n_0 += n * (n - 1) // 2
        for (o1, p1), (o2, p2) in combinations(pts, 2):
            x_tied = o1 == o2
            y_tied = p1 == p2
            if x_tied and y_tied:
                n_1 += 1; n_2 += 1
            elif x_tied:
                n_1 += 1
            elif y_tied:
                n_2 += 1
            elif (o1 < o2) == (p1 < p2):
                n_c += 1
            else:
                n_d += 1
        if n >= 2:
            order_rank_within = rankdata([p[0] for p in pts], method="average")
            pos_rank_within = rankdata([p[1] for p in pts], method="average")
            footrule_sum += np.sum(np.abs(order_rank_within - pos_rank_within))
            footrule_max += (n * n) // 2
    return n_c, n_d, n_1, n_2, n_0, footrule_sum, footrule_max


def pooled_weightedtau(by_module):
    z_sum, weight_sum, n_modules_used = 0.0, 0.0, 0
    for module, pts in by_module.items():
        if len(pts) < 3:
            continue
        orders = [p[0] for p in pts]
        positions = [p[1] for p in pts]
        if len(set(orders)) < 2 or len(set(positions)) < 2:
            continue
        tau_w, _ = weightedtau(orders, positions)
        if np.isnan(tau_w):
            continue
        tau_w = float(np.clip(tau_w, -0.9999, 0.9999))
        n = len(pts)
        w = n - 3 if n > 3 else 1
        z_sum += w * np.arctanh(tau_w)
        weight_sum += w
        n_modules_used += 1
    if weight_sum <= 0:
        return float("nan"), 0
    return float(np.tanh(z_sum / weight_sum)), n_modules_used


HARD_GATE_LEAN_KINDS = {"ctor", "axiom", "opaque"}
HARD_GATE_NL_KINDS = {"remark", "example", "definition-intro", "corollary-intro", "theorem-intro"}


def apply_hard_gates(prob_matrix, lean_kind, lean_name, nl_kind):
    from build_features_f import is_autogen_name
    pm = prob_matrix.copy()
    lean_mask = np.array([k in HARD_GATE_LEAN_KINDS or is_autogen_name(n) for k, n in zip(lean_kind, lean_name)])
    nl_mask = np.array([k in HARD_GATE_NL_KINDS for k in nl_kind])
    pm[:, lean_mask] = 0.0
    pm[nl_mask, :] = 0.0
    return pm


def main():
    from npz_io import load_npz
    with open(REPO_ROOT / "formalizes_gbm_v2" / "hungarian_cache.pkl", "rb") as f:
        cache = pickle.load(f)

    agg = {"true": defaultdict(float), "pred": defaultdict(float)}
    wtau_z = {"true": [], "pred": []}

    for project in PROJECTS:
        _, nl_positions, lean_module, order_ranks, lean_keys, coverage, d = project_data(project)
        truth = d["truth"]
        true_edges = [(i, int(j)) for i, matches in enumerate(truth) for j in matches]

        prob_matrix, _ = cache[project]
        gated_pm = apply_hard_gates(prob_matrix, d["lean_kind"], d["lean_name"], d["nl_kind"])
        pred_edges = list(hungarian_assign(gated_pm, threshold=0.15).items())

        for label, edges in (("true", true_edges), ("pred", pred_edges)):
            by_module = collect_module_points(edges, nl_positions, lean_module, order_ranks, lean_keys)
            n_c, n_d, n_1, n_2, n_0, fs, fm = pooled_counts_and_footrule(by_module)
            agg[label]["n_c"] += n_c; agg[label]["n_d"] += n_d
            agg[label]["n_1"] += n_1; agg[label]["n_2"] += n_2; agg[label]["n_0"] += n_0
            agg[label]["footrule_sum"] += fs; agg[label]["footrule_max"] += fm

    def summarize(label):
        a = agg[label]
        gamma = (a["n_c"] - a["n_d"]) / (a["n_c"] + a["n_d"]) if (a["n_c"] + a["n_d"]) else float("nan")
        tau_a = (a["n_c"] - a["n_d"]) / a["n_0"] if a["n_0"] else float("nan")
        denom_b = math.sqrt((a["n_0"] - a["n_1"]) * (a["n_0"] - a["n_2"]))
        tau_b = (a["n_c"] - a["n_d"]) / denom_b if denom_b else float("nan")
        footrule_sim = 1 - (a["footrule_sum"] / a["footrule_max"]) if a["footrule_max"] else float("nan")
        return gamma, tau_a, tau_b, footrule_sim

    print(f"{'metric':30s} {'ground truth':>14s} {'predicted':>14s}")
    for name, idx in [("gamma (= prior 'tau')", 0), ("Kendall tau-a", 1), ("Kendall tau-b", 2), ("footrule similarity", 3)]:
        g_true = summarize("true")[idx]
        g_pred = summarize("pred")[idx]
        print(f"{name:30s} {g_true:+14.4f} {g_pred:+14.4f}")

    # weightedtau needs its own per-project pass (not additively poolable)
    wt_true_vals, wt_pred_vals = [], []
    for project in PROJECTS:
        _, nl_positions, lean_module, order_ranks, lean_keys, coverage, d = project_data(project)
        truth = d["truth"]
        true_edges = [(i, int(j)) for i, matches in enumerate(truth) for j in matches]
        prob_matrix, _ = cache[project]
        gated_pm = apply_hard_gates(prob_matrix, d["lean_kind"], d["lean_name"], d["nl_kind"])
        pred_edges = list(hungarian_assign(gated_pm, threshold=0.15).items())

        by_module_true = collect_module_points(true_edges, nl_positions, lean_module, order_ranks, lean_keys)
        by_module_pred = collect_module_points(pred_edges, nl_positions, lean_module, order_ranks, lean_keys)
        wt_true, nm_true = pooled_weightedtau(by_module_true)
        wt_pred, nm_pred = pooled_weightedtau(by_module_pred)
        wt_true_vals.append((wt_true, nm_true))
        wt_pred_vals.append((wt_pred, nm_pred))
        print(f"  [{project}] weightedtau true={wt_true:+.4f} (n_mod={nm_true})  pred={wt_pred:+.4f} (n_mod={nm_pred})")

    # pool weightedtau across projects the same Fisher-z way
    def fisher_pool(vals_with_n):
        z_sum = sum(np.arctanh(np.clip(v, -0.9999, 0.9999)) * max(n - 3, 1) for v, n in vals_with_n if not np.isnan(v))
        w_sum = sum(max(n - 3, 1) for v, n in vals_with_n if not np.isnan(v))
        return float(np.tanh(z_sum / w_sum)) if w_sum else float("nan")

    print(f"{'weighted (top-heavy) tau':30s} {fisher_pool(wt_true_vals):+14.4f} {fisher_pool(wt_pred_vals):+14.4f}   [Fisher-z pooled -- inherits small-module bias, see rho caveat]")


if __name__ == "__main__":
    main()
