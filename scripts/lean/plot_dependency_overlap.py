"""
Static comparison plots for dependency_overlap_metrics.py's summary.json.

Produces two PNGs in the same output directory as summary.json:

  dependency_overlap_pooled.png
    3 rows (dependency_refs / proof_dependency_refs / combined_refs) x 4 cols
    (jaccard, overlap, dice, cosine) -- density-normalized histograms of the
    FORMALIZES-same-entity ("positive") pairs overlaid on the not-linked
    ("negative") pairs, pooled across every configured project. Uses the
    "whole project" negative scope (see dependency_overlap_metrics.py) --
    the interactive artifact carries the "same module" scope toggle.
    raw_count is intentionally excluded here: each project has its own
    dependency vocabulary size, so a raw intersection count of e.g. 5 means
    something different in a small project than a large one, and pooling it
    directly would be misleading. Since every project's negative histogram
    already shares the same [0, 1] bin edges for the four normalized metrics,
    pooling is just an elementwise sum of bin counts across projects, and
    pooling the (small) positive-class raw value lists is a plain
    concatenation.

  dependency_overlap_by_project.png
    Per-project median +/- IQR comparison (positive vs negative) for the
    jaccard metric, one panel per dependency-field variant, to check that the
    pooled effect isn't an artifact of one large project dominating the pool.

Usage: python plot_dependency_overlap.py [summary_dir]
       (default: ../../dependency_overlap relative to this file)
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

# Palette slots 1 (blue) and 2 (orange) from the project's validated
# categorical palette -- two series, well clear of the CVD floor.
COLOR_NEGATIVE = "#2a78d6"   # not FORMALIZES-linked
COLOR_POSITIVE = "#eb6834"   # FORMALIZES-same-entity
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
SURFACE = "#fcfcfb"

VARIANTS = ["dependency_refs", "proof_dependency_refs", "combined_refs"]
NORMALIZED_METRICS = ["jaccard", "overlap", "dice", "cosine"]
METRIC_LABELS = {
    "jaccard": "Jaccard",
    "overlap": "Overlap coeff. (Simpson)",
    "dice": "Dice",
    "cosine": "Cosine",
    "raw_count": "Raw shared-dependency count",
}
VARIANT_LABELS = {
    "dependency_refs": "dependency_refs (statement-level deps)",
    "proof_dependency_refs": "proof_dependency_refs (proof-term deps)",
    "combined_refs": "combined_refs (dependency_refs ∪ proof_dependency_refs)",
}


def degenerate_combined_note(projects):
    degenerate = [p["database"] for p in projects if p.get("combined_equals_dependency_refs_only")]
    if not degenerate:
        return ""
    return f"combined_refs == dependency_refs for {', '.join(degenerate)} (no proof_dependency_refs available)"


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRIDLINE)
    ax.tick_params(colors=INK_MUTED, labelsize=8)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def pool_negative_histogram(projects, variant, metric):
    edges = None
    total_counts = None
    for proj in projects:
        if variant not in proj["variants"]:
            continue
        hist = proj["variants"][variant][metric]["negative_whole_project"]["histogram"]
        counts = np.asarray(hist["counts"], dtype=np.float64)
        if edges is None:
            edges = np.asarray(hist["bin_edges"])
            total_counts = counts.copy()
        else:
            total_counts += counts
    return edges, total_counts


def pool_positive_values(projects, variant, metric):
    values = []
    for proj in projects:
        if variant not in proj["variants"]:
            continue
        vals = proj["variants"][variant][metric]["positive"]["values"]
        values.extend(vals)
    return np.asarray(values, dtype=np.float64)


def excluded_projects_note(projects, variant):
    missing = [p["database"] for p in projects if variant not in p["variants"]]
    if not missing:
        return ""
    return f" ({', '.join(missing)} excluded -- extractor did not emit {variant} for it)"


def plot_pooled(projects, out_path):
    fig, axes = plt.subplots(len(VARIANTS), len(NORMALIZED_METRICS),
                              figsize=(4.2 * len(NORMALIZED_METRICS), 3.6 * len(VARIANTS)),
                              facecolor=SURFACE)
    project_names = ", ".join(p["database"] for p in projects)
    fig.suptitle("Dependency overlap: FORMALIZES-same-entity pairs vs. all other pairs (whole-project scope)\n"
                  f"(pooled across: {project_names})",
                  fontsize=11, color=INK_PRIMARY, y=1.02)

    for row, variant in enumerate(VARIANTS):
        for col, metric in enumerate(NORMALIZED_METRICS):
            ax = axes[row, col]
            style_axes(ax)

            edges, neg_counts = pool_negative_histogram(projects, variant, metric)
            centers = (edges[:-1] + edges[1:]) / 2
            width = edges[1] - edges[0]
            neg_density = neg_counts / (neg_counts.sum() * width) if neg_counts.sum() > 0 else neg_counts
            ax.bar(centers, neg_density, width=width * 0.95, color=COLOR_NEGATIVE, alpha=0.55,
                   label="not FORMALIZES-linked", zorder=2)

            pos_vals = pool_positive_values(projects, variant, metric)
            if pos_vals.size:
                pos_counts, _ = np.histogram(pos_vals, bins=edges)
                pos_density = pos_counts / (pos_counts.sum() * width) if pos_counts.sum() > 0 else pos_counts
                ax.bar(centers, pos_density, width=width * 0.95, color=COLOR_POSITIVE, alpha=0.65,
                       label="FORMALIZES-same-entity", zorder=3)
                ax.axvline(np.median(pos_vals), color=COLOR_POSITIVE, linewidth=1.5, linestyle="--", zorder=4)

            ax.set_xlim(0, 1)
            if row == 0:
                ax.set_title(METRIC_LABELS[metric], fontsize=10, color=INK_PRIMARY)
            if col == 0:
                ax.set_ylabel(VARIANT_LABELS[variant], fontsize=8.5, color=INK_SECONDARY)
            ax.set_xlabel(metric, fontsize=8, color=INK_MUTED)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLOR_NEGATIVE, alpha=0.55),
        plt.Rectangle((0, 0), 1, 1, color=COLOR_POSITIVE, alpha=0.65),
    ]
    fig.legend(handles, ["not FORMALIZES-linked", "FORMALIZES-same-entity (dashed = median)"],
               loc="lower center", ncol=2, frameon=False, fontsize=9.5,
               labelcolor=INK_SECONDARY, bbox_to_anchor=(0.5, -0.05))

    caveats = [note for note in (excluded_projects_note(projects, v).strip(" ()") for v in VARIANTS) if note]
    degenerate = degenerate_combined_note(projects)
    if degenerate:
        caveats.append(degenerate)
    no_positives = [p["database"] for p in projects if p["n_positive_pairs"] == 0]
    if no_positives:
        caveats.append(f"{', '.join(no_positives)} has no same-entity pairs")
    if caveats:
        fig.text(0.5, -0.01, "; ".join(caveats), ha="center", fontsize=8, color=INK_MUTED, style="italic")

    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(out_path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_by_project(projects, out_path):
    with_positives = [p for p in projects if p["n_positive_pairs"] > 0]
    names = [p["database"] for p in with_positives]
    x = np.arange(len(names))
    bar_width = 0.35

    fig, axes = plt.subplots(1, len(VARIANTS), figsize=(6.5 * len(VARIANTS), 4.2), facecolor=SURFACE)
    if len(VARIANTS) == 1:
        axes = [axes]

    for ax, variant in zip(axes, VARIANTS):
        style_axes(ax)
        for offset, (label, color, cls) in enumerate([
            ("not FORMALIZES-linked", COLOR_NEGATIVE, "negative_whole_project"),
            ("FORMALIZES-same-entity", COLOR_POSITIVE, "positive"),
        ]):
            medians, lo, hi = [], [], []
            for proj in with_positives:
                if variant not in proj["variants"]:
                    medians.append(np.nan)
                    lo.append(0.0)
                    hi.append(0.0)
                    continue
                stats = proj["variants"][variant]["jaccard"][cls]["stats"]
                medians.append(stats["median"])
                lo.append(stats["median"] - stats["p25"])
                hi.append(stats["p75"] - stats["median"])
            xs = x + (offset - 0.5) * bar_width
            ax.bar(xs, medians, width=bar_width, color=color, alpha=0.75, label=label, zorder=2)
            ax.errorbar(xs, medians, yerr=[lo, hi], fmt="none", ecolor=INK_SECONDARY,
                        elinewidth=1, capsize=3, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5, color=INK_SECONDARY)
        ax.set_ylabel("Jaccard (median, IQR whiskers)", fontsize=9, color=INK_SECONDARY)
        ax.set_title(VARIANT_LABELS[variant], fontsize=10, color=INK_PRIMARY)
        ax.set_ylim(bottom=0)

    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY, loc="upper left")
    fig.suptitle("Jaccard overlap by project: FORMALIZES-same-entity vs. not (whole-project scope)",
                 fontsize=11, color=INK_PRIMARY)

    caveats = [note for note in (excluded_projects_note(projects, v).strip(" ()") for v in VARIANTS) if note]
    if caveats:
        caveats = [c + " (bar omitted)" for c in caveats]
    degenerate = degenerate_combined_note(projects)
    if degenerate:
        caveats.append(degenerate)
    if caveats:
        fig.text(0.5, -0.02, "; ".join(caveats), ha="center", fontsize=8, color=INK_MUTED, style="italic")

    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(out_path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    summary_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "dependency_overlap"
    with open(summary_dir / "summary.json", encoding="utf-8") as f:
        data = json.load(f)
    projects = data["projects"]

    pooled_path = summary_dir / "dependency_overlap_pooled.png"
    plot_pooled(projects, pooled_path)
    print(f"Wrote {pooled_path}")

    by_project_path = summary_dir / "dependency_overlap_by_project.png"
    plot_by_project(projects, by_project_path)
    print(f"Wrote {by_project_path}")


if __name__ == "__main__":
    main()
