"""
Sweep both abstention thresholds of the primary pipeline (Hungarian
assignment scored by GBM-A, second-node slot granted by the joint
second-slot model) and report pooled precision/recall/F1/F2 as heatmaps.

  t_a (x-axis): GBM-A abstention threshold. Gates the primary Hungarian
    assignment (hungarian_match_a.hungarian_assign) AND the null-diagonal of
    the RIGOROUS second-slot assignment (second_slot_common.
    rigorous_second_pass) -- exactly as hungarian_match_a.main() does by
    reusing NULL_THRESHOLD_PROB for both. Production default: see
    hungarian_match_a.NULL_THRESHOLD_PROB (this module imports it live as
    PRODUCTION_T_A rather than hardcoding a copy).
  t_b (y-axis): joint (second-GBM) threshold. Gates which NL rows are
    "flagged" as second-slot candidates (joint_score > t_b) before the
    RIGOROUS second pass tries to grant them a collision-free slot.
    Production default: hungarian_match_a.SECOND_SLOT_THRESHOLD_PROB.

This is a DIAGNOSTIC of the pooled LOPO landscape, not the selection rule:
picking a cell here reads all six held-out projects' labels at once. The
evaluated pipeline selects (t_a, t_b) inside each fold (nested_lopo.py);
nested_lopo.py also reports the all-six operating point that the module
constants should hold.

For a fixed t_a, the primary assignment doesn't depend on t_b; for a fixed
t_b, the flagged-row set doesn't depend on t_a. Both axes are therefore
precomputed once per threshold value (n Hungarian solves + n filters over
the joint table), and only the cheap second-pass linear_sum_assignment is
rerun per (t_a, t_b) cell -- n^2 x 6 projects small solves.

Metrics are pooled across projects (tp/fp/fn summed, not averaged per
project), matching evaluate_project()/eval_edges() elsewhere in this
pipeline.

Usage: python threshold_sweep_heatmap.py
Writes: formalizes_gbm_v2/threshold_sweep_grids.npz (raw grids, for replotting)
        formalizes_gbm_v2/threshold_sweep_heatmaps.png
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dense_features_a import compute_dense_features
from hard_gates import gated_lean_mask, gated_nl_mask
from hungarian_match_a import DATA_DIR, NULL_THRESHOLD_PROB, hungarian_assign, score_dense_matrix, train_fold_model
from npz_io import PROJECTS, load_npz
from nested_lopo import NestedLOPO
from second_slot_common import rigorous_second_pass

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
SURFACE = "#fcfcfb"
COLOR_POSITIVE = "#eb6834"  # F2-optimal marker, matches plot_dependency_overlap.py's accent
# Repo's validated categorical palette, slots 1-3 -- the only prefix that
# clears the all-pairs CVD/contrast floors together (see dataviz skill's
# references/palette.md), so line-chart series stay within it.
COLOR_SLOT1 = "#2a78d6"  # blue
COLOR_SLOT2 = COLOR_POSITIVE  # orange
COLOR_SLOT3 = "#1baf7a"  # aqua

THRESHOLDS = np.round(np.arange(0.0, 1.0001, 0.01), 2)
PRODUCTION_T_A = NULL_THRESHOLD_PROB


def build_project_cache():
    base_df = pd.read_csv(DATA_DIR / "category_a.csv")
    cache = {}
    for project in PROJECTS:
        model, calibrator, feature_cols = train_fold_model(base_df, project)
        features, dense_cols, lean_name = compute_dense_features(project)
        assert dense_cols == feature_cols, (dense_cols, feature_cols)
        prob_matrix = score_dense_matrix(model, calibrator, feature_cols, features)
        d = load_npz(project)
        # Same hard gates hungarian_match_a.main() applies in production
        # (never-formalized NL/FL kinds) -- the sweep must match production
        # behavior or its threshold optimum doesn't transfer.
        nl_gate = gated_nl_mask(d["nl_kind"])
        lean_gate = gated_lean_mask(lean_name, d["lean_kind"])
        truth = d["truth"]
        cache[project] = dict(prob_matrix=prob_matrix, truth=truth, n_lean=len(lean_name),
                               nl_gate=nl_gate, lean_gate=lean_gate)
        print(f"  scored {project}: prob_matrix={prob_matrix.shape}")
    return cache


def true_edges_of(truth):
    return {(i, int(j)) for i, matches in enumerate(truth) for j in matches}


def pooled_prf(pred_edges_by_project, true_edges_by_project):
    tp = fp = fn = 0
    for project, pred_edges in pred_edges_by_project.items():
        true_edges = true_edges_by_project[project]
        tp += len(pred_edges & true_edges)
        fp += len(pred_edges - true_edges)
        fn += len(true_edges - pred_edges)
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    denom1 = precision + recall
    f1 = 2 * precision * recall / denom1 if denom1 == denom1 and denom1 > 0 else float("nan")
    denom2 = 4 * precision + recall
    f2 = 5 * precision * recall / denom2 if denom2 == denom2 and denom2 > 0 else float("nan")
    return precision, recall, f1, f2


def run_sweep(project_cache, joint_df):
    true_edges_by_project = {p: true_edges_of(project_cache[p]["truth"]) for p in PROJECTS}

    print("Precomputing primary assignment per t_a ...")
    primary_by_ta = {}
    for t_a in THRESHOLDS:
        primary_edges, used_columns = {}, {}
        for project in PROJECTS:
            assignment = hungarian_assign(
                project_cache[project]["prob_matrix"], threshold=t_a,
                nl_gate=project_cache[project]["nl_gate"], lean_gate=project_cache[project]["lean_gate"],
            )
            primary_edges[project] = set(assignment.items())
            used_columns[project] = set(assignment.values())
        primary_by_ta[t_a] = (primary_edges, used_columns)

    print("Precomputing flagged rows per t_b ...")
    flagged_by_tb = {
        t_b: {
            project: joint_df[(joint_df["database"] == project) & (joint_df["joint_score"] > t_b)]
            for project in PROJECTS
        }
        for t_b in THRESHOLDS
    }

    n = len(THRESHOLDS)
    precision = np.full((n, n), np.nan)
    recall = np.full((n, n), np.nan)
    f1 = np.full((n, n), np.nan)
    f2 = np.full((n, n), np.nan)

    print("Sweeping (t_a, t_b) grid ...")
    for bi, t_b in enumerate(THRESHOLDS):
        for ai, t_a in enumerate(THRESHOLDS):
            primary_edges, used_columns = primary_by_ta[t_a]
            pred_edges_by_project = {}
            for project in PROJECTS:
                second_pass = rigorous_second_pass(
                    flagged_by_tb[t_b][project],
                    project_cache[project]["prob_matrix"],
                    used_columns[project],
                    project_cache[project]["n_lean"],
                    t_a,
                    nl_gate=project_cache[project]["nl_gate"],
                    lean_gate=project_cache[project]["lean_gate"],
                )
                pred_edges_by_project[project] = primary_edges[project] | set(second_pass.items())
            p, r, f1v, f2v = pooled_prf(pred_edges_by_project, true_edges_by_project)
            precision[bi, ai], recall[bi, ai], f1[bi, ai], f2[bi, ai] = p, r, f1v, f2v
        print(f"  t_b={t_b:.2f} done")

    return precision, recall, f1, f2


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=INK_MUTED, labelsize=7.5)


def argmax_cell(grid):
    best_bi, best_ai, best_val = None, None, -1.0
    n = grid.shape[0]
    for bi in range(n):
        for ai in range(n):
            if grid[bi, ai] == grid[bi, ai] and grid[bi, ai] > best_val:  # skip NaN
                best_val, best_bi, best_ai = grid[bi, ai], bi, ai
    return best_ai, best_bi, best_val


def plot_metric_heatmaps(panels, out_path, suptitle, ncols=2, figsize_per_panel=(4.9, 5.0)):
    """panels: list of (title, grid) pairs. Color scale is shared across
    exactly the panels passed in, stretched to their combined observed
    range -- callers control which metrics compete for hue contrast by
    choosing which panels to include.
    """
    n = len(THRESHOLDS)
    step = THRESHOLDS[1] - THRESHOLDS[0]
    label_every = max(1, round(0.20 / step))  # ticks every ~0.20 regardless of grid resolution
    tick_idx = list(range(0, n, label_every))
    tick_labels = [f"{THRESHOLDS[i]:.2f}" for i in tick_idx]

    # The last two panels passed are always (..., F1) and (..., F2) by convention
    # of this module's two callers; grab their argmax for the star/diamond markers.
    _, f1_grid = panels[-2]
    _, f2_grid = panels[-1]
    f1_ai, f1_bi, f1_val = argmax_cell(f1_grid)
    f2_ai, f2_bi, f2_val = argmax_cell(f2_grid)

    # viridis, not a single-hue ramp: value is carried by hue (purple -> teal
    # -> green -> yellow), not just lightness, so adjacent cells separate
    # more easily by eye. Still perceptually uniform and colorblind-safe,
    # unlike a jet/rainbow map.
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(GRIDLINE)
    # Shared scale across the passed-in panels, stretched to their observed
    # range rather than a fixed [0,1] -- nothing here goes below/above the
    # combined min/max, so a fixed [0,1] norm would waste ramp on values that
    # never occur and compress the part that does.
    all_vals = np.concatenate([g[np.isfinite(g)].ravel() for _, g in panels])
    vmin = np.floor(all_vals.min() * 20) / 20
    vmax = np.ceil(all_vals.max() * 20) / 20
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)

    nrows = -(-len(panels) // ncols)  # ceil
    w, h = figsize_per_panel
    # Explicit GridSpec (not tight/constrained_layout) so the shared colorbar
    # column and the dedicated legend row each get reserved space instead of
    # fighting the auto-layout engine for room.
    fig = plt.figure(figsize=(w * ncols, h * nrows + 0.8), facecolor=SURFACE)
    height_ratios = [1] * nrows + [0.14 * nrows]
    width_ratios = [1] * ncols + [0.05]
    gs = fig.add_gridspec(nrows + 1, ncols + 1, height_ratios=height_ratios, width_ratios=width_ratios,
                           hspace=0.4, wspace=0.28, left=0.09, right=0.88, top=0.88, bottom=0.06)
    axes = [fig.add_subplot(gs[i // ncols, i % ncols]) for i in range(len(panels))]
    cax = fig.add_subplot(gs[0:nrows, ncols])
    legend_ax = fig.add_subplot(gs[nrows, :])
    legend_ax.axis("off")

    im = None
    for ax, (title, grid) in zip(axes, panels):
        style_axes(ax)
        im = ax.imshow(np.ma.masked_invalid(grid), origin="lower", cmap=cmap, norm=norm, aspect="equal")
        ax.set_title(title, fontsize=11, color=INK_PRIMARY)
        ax.set_xticks(tick_idx); ax.set_xticklabels(tick_labels, rotation=45, ha="right")
        ax.set_yticks(tick_idx); ax.set_yticklabels(tick_labels)
        ax.set_xlabel("GBM-A abstention threshold $t_a$", fontsize=9, color=INK_SECONDARY)
        ax.set_ylabel("Second-GBM (joint) threshold $t_b$", fontsize=9, color=INK_SECONDARY)

        ax.plot(f1_ai, f1_bi, marker="*", markersize=14, markeredgecolor=INK_PRIMARY,
                markerfacecolor="none", markeredgewidth=1.4, zorder=5)
        ax.plot(f2_ai, f2_bi, marker="D", markersize=8, markeredgecolor=COLOR_POSITIVE,
                markerfacecolor="none", markeredgewidth=1.6, zorder=5)

    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(colors=INK_MUTED, labelsize=8)

    legend_handles = [
        plt.Line2D([], [], marker="*", markersize=13, linestyle="none",
                   markeredgecolor=INK_PRIMARY, markerfacecolor="none", markeredgewidth=1.4,
                   label=f"best-F1 cell ($t_a$={THRESHOLDS[f1_ai]:.2f}, $t_b$={THRESHOLDS[f1_bi]:.2f}, F1={f1_val:.4f})"),
        plt.Line2D([], [], marker="D", markersize=7.5, linestyle="none",
                   markeredgecolor=COLOR_POSITIVE, markerfacecolor="none", markeredgewidth=1.6,
                   label=f"best-F2 cell ($t_a$={THRESHOLDS[f2_ai]:.2f}, $t_b$={THRESHOLDS[f2_bi]:.2f}, F2={f2_val:.4f})"),
    ]
    legend_ax.legend(handles=legend_handles, loc="center", ncol=2, frameon=False, fontsize=9.5,
                      labelcolor=INK_SECONDARY)

    fig.suptitle(suptitle, fontsize=10.5, color=INK_PRIMARY)
    fig.savefig(out_path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_heatmaps(precision, recall, f1, f2, out_path):
    plot_metric_heatmaps(
        [("Precision", precision), ("Recall", recall), ("F1", f1), ("F2", f2)],
        out_path,
        "Primary pipeline: pooled precision/recall/F1/F2 vs. abstention thresholds",
        ncols=2,
    )


def plot_f1_f2_heatmaps(f1, f2, out_path):
    plot_metric_heatmaps(
        [("F1", f1), ("F2", f2)],
        out_path,
        "Primary pipeline: pooled F1/F2 vs. abstention thresholds (hue range tuned to F1/F2's own data)",
        ncols=2,
        figsize_per_panel=(5.4, 5.2),
    )


def plot_tb_slices(precision, recall, f1, f2, out_path):
    """The heatmap's color channel can't resolve t_b's effect: it's a few
    points of metric movement against a t_a-driven range several times
    larger, so it reads as flat regardless of colormap or scale. Position on
    an axis has far more resolution than color for that -- so this is a
    companion figure: metric vs. t_b as a line, one line per t_a slice,
    y-axis free to autoscale to the actual (small) variation.
    """
    panels = [("Precision", precision), ("Recall", recall), ("F1", f1), ("F2", f2)]
    slice_colors = [COLOR_SLOT1, COLOR_SLOT2, COLOR_SLOT3]

    f1_ai, f1_bi, f1_val = argmax_cell(f1)
    f2_ai, f2_bi, f2_val = argmax_cell(f2)

    # Slices are chosen from the actual data (production t_a, plus wherever
    # F1/F2 turn out to peak) rather than a fixed list -- at higher grid
    # resolutions the optimum can land anywhere, and a hardcoded slice list
    # would silently stop lining up with the star/diamond markers.
    prod_ai = int(np.argmin(np.abs(THRESHOLDS - PRODUCTION_T_A)))
    slice_ai = []
    for ai in (prod_ai, f1_ai, f2_ai):
        if ai not in slice_ai:
            slice_ai.append(ai)
    if len(slice_ai) < 3:
        for ta in (0.30, 0.50):
            ai = int(np.argmin(np.abs(THRESHOLDS - ta)))
            if ai not in slice_ai:
                slice_ai.append(ai)
            if len(slice_ai) == 3:
                break

    def slice_label(ai):
        ta = THRESHOLDS[ai]
        tag = " (production)" if ai == prod_ai else ""
        return f"$t_a$={ta:.2f}" + tag

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 8.2), facecolor=SURFACE)
    for ax, (title, grid) in zip(axes.flat, panels):
        style_axes(ax)
        ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for ai, color in zip(slice_ai, slice_colors):
            ax.plot(THRESHOLDS, grid[:, ai], color=color, linewidth=1.8, label=slice_label(ai), zorder=3)
            ax.text(THRESHOLDS[-1] + 0.02, grid[-1, ai], f"$t_a$={THRESHOLDS[ai]:.2f}", fontsize=7.5,
                    color=color, va="center", ha="left")
        if f1_ai in slice_ai:
            ax.plot(THRESHOLDS[f1_bi], grid[f1_bi, f1_ai], marker="*", markersize=13,
                    markeredgecolor=INK_PRIMARY, markerfacecolor="none", markeredgewidth=1.4, zorder=5)
        if f2_ai in slice_ai:
            ax.plot(THRESHOLDS[f2_bi], grid[f2_bi, f2_ai], marker="D", markersize=7,
                    markeredgecolor=INK_PRIMARY, markerfacecolor="none", markeredgewidth=1.6, zorder=5)
        ax.set_title(title, fontsize=11, color=INK_PRIMARY)
        ax.set_xlabel("Second-GBM (joint) threshold $t_b$", fontsize=9, color=INK_SECONDARY)
        ax.set_xlim(0, 1.18)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    handles = [plt.Line2D([], [], color=c, linewidth=1.8, label=slice_label(ai))
               for ai, c in zip(slice_ai, slice_colors)]
    handles += [
        plt.Line2D([], [], marker="*", markersize=12, linestyle="none", markeredgecolor=INK_PRIMARY,
                   markerfacecolor="none", markeredgewidth=1.4,
                   label=f"best-F1 ($t_a$={THRESHOLDS[f1_ai]:.2f}, $t_b$={THRESHOLDS[f1_bi]:.2f}, F1={f1_val:.4f})"),
        plt.Line2D([], [], marker="D", markersize=6.5, linestyle="none", markeredgecolor=INK_PRIMARY,
                   markerfacecolor="none", markeredgewidth=1.6,
                   label=f"best-F2 ($t_a$={THRESHOLDS[f2_ai]:.2f}, $t_b$={THRESHOLDS[f2_bi]:.2f}, F2={f2_val:.4f})"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9,
               labelcolor=INK_SECONDARY, bbox_to_anchor=(0.5, -0.06))

    fig.suptitle("Second-GBM (joint) threshold's effect, isolated: metric vs. $t_b$ at fixed $t_a$ slices",
                 fontsize=11, color=INK_PRIMARY)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out_path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    import time
    cache_path = DATA_DIR / "threshold_sweep_grids.npz"
    if "--replot" in _sys.argv and cache_path.exists():
        d = np.load(cache_path)
        assert np.array_equal(d["thresholds"], THRESHOLDS), "cached grid uses a different threshold set; rerun without --replot"
        precision, recall, f1, f2 = d["precision"], d["recall"], d["f1"], d["f2"]
    else:
        t0 = time.perf_counter()
        print("Building per-project GBM-A dense score matrices ...")
        project_cache = build_project_cache()
        t1 = time.perf_counter()
        print(f"  ({t1 - t0:.1f}s)")
        print("Computing joint (second-GBM) scores ...")
        joint_df = NestedLOPO(verbose=False).lopo_joint_table()
        t2 = time.perf_counter()
        print(f"  ({t2 - t1:.1f}s)")
        precision, recall, f1, f2 = run_sweep(project_cache, joint_df)
        t3 = time.perf_counter()
        print(f"  sweep took {t3 - t2:.1f}s for {len(THRESHOLDS)}x{len(THRESHOLDS)} grid")

        np.savez(cache_path, thresholds=THRESHOLDS, precision=precision, recall=recall, f1=f1, f2=f2)
        print(f"Wrote {cache_path}")

    out_path = DATA_DIR / "threshold_sweep_heatmaps.png"
    plot_heatmaps(precision, recall, f1, f2, out_path)
    print(f"Wrote {out_path}")

    f1f2_path = DATA_DIR / "threshold_sweep_f1_f2_heatmaps.png"
    plot_f1_f2_heatmaps(f1, f2, f1f2_path)
    print(f"Wrote {f1f2_path}")

    slices_path = DATA_DIR / "threshold_sweep_tb_slices.png"
    plot_tb_slices(precision, recall, f1, f2, slices_path)
    print(f"Wrote {slices_path}")


if __name__ == "__main__":
    main()
