"""
Fit a baseline Mahalanobis (Covariance) metric on the Family A + Family C
feature table produced by get_features.py, and visualize it.

Only the metric-facing columns are used -- excludes diff_text and
depcount_signeddiff (directional, reserved for a future direction-analysis
step) and jaccard_text (diagnostic-only), per the conventions documented in
metriclearning/features_metadata.md. Also excludes the raw, unnormalized
get_pairs.py bonus columns (fl_dependency_*, fl_group_size, nl_contains_*)
since those haven't been normalized yet.

Usage: python metric_learning.py [features.csv] [-o metric_learning.png]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import metric_learn
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

METRIC_FACING_COLUMNS = [
    "nl_indeg", "fl_indeg", "indeg_ratio", "indeg_ratio_raw",
    "nl_depcount", "fl_depcount_total", "fl_depcount_project",
    "nl_depcount_pct", "fl_depcount_project_pct", "depcount_absdiff",
    "c_NL_to_FL", "c_FL_to_NL", "sum_text", "absdiff_text",
]


def load_features(path):
    df = pd.read_csv(path)
    before = len(df)
    df = df.dropna(subset=METRIC_FACING_COLUMNS).reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped} row(s) with NaN in metric-facing columns (empty token-set instances).")
    return df


def fit_metric(df):
    X = df[METRIC_FACING_COLUMNS].to_numpy(dtype=float)
    cov = metric_learn.Covariance().fit(X)
    return cov, cov.transform(X)


def plot_grouped_distance_heatmap(ax, dist, nl_ids):
    order = np.argsort(nl_ids, kind="stable")
    sorted_dist = dist[np.ix_(order, order)]
    im = ax.imshow(sorted_dist, cmap="viridis_r")

    sorted_ids = nl_ids[order]
    boundaries = np.where(sorted_ids[1:] != sorted_ids[:-1])[0] + 0.5
    for b in boundaries:
        ax.axhline(b, color="red", linewidth=0.5, alpha=0.6)
        ax.axvline(b, color="red", linewidth=0.5, alpha=0.6)

    ax.set_title("Pairwise distance, grouped by NL parent\n(red lines = group boundaries)")
    ax.set_xlabel("instance (sorted by nl_id)")
    ax.set_ylabel("instance (sorted by nl_id)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Mahalanobis distance")


def plot_containment_scatter(ax, df):
    """Both directions of Family A's directed textual containment, plotted
    directly instead of through the whitened/PCA metric space -- isolates
    the text-overlap signal from the degree (Family C) features, which is
    what dominates the PCA view (see the nl_indeg=16 and nl_depcount=4
    outlier groups)."""
    codes, uniques = pd.factorize(df["nl_id"].to_numpy())
    lim = max(df["c_NL_to_FL"].max(), df["c_FL_to_NL"].max()) * 1.05
    ax.plot([0, lim], [0, lim], color="gray", linewidth=0.8, linestyle="--", zorder=0)
    scatter = ax.scatter(
        df["c_NL_to_FL"], df["c_FL_to_NL"], c=codes, cmap="tab20", s=40, edgecolor="black", linewidth=0.3
    )
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_title(f"Directed textual containment\n(colored by NL parent, {len(uniques)} groups)")
    ax.set_xlabel("c_NL_to_FL  (fraction of NL witnessed in FL)")
    ax.set_ylabel("c_FL_to_NL  (fraction of FL witnessed in NL)")
    return scatter


def plot_within_vs_cross_distance(ax, dist, nl_ids):
    n = len(nl_ids)
    within, cross = [], []
    for i in range(n):
        for j in range(i + 1, n):
            (within if nl_ids[i] == nl_ids[j] else cross).append(dist[i, j])

    ax.boxplot(
        [within, cross],
        tick_labels=[f"within NL parent\n(n={len(within)})", f"cross NL parent\n(n={len(cross)})"],
    )
    ax.set_title("Pairwise distance: within vs. across NL parent")
    ax.set_ylabel("Mahalanobis distance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default="metriclearning/features.csv")
    parser.add_argument("-o", "--output", help="Path to write the figure (default: <input dir>/metric_learning.png)")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_path = Path(args.output) if args.output else input_path.parent / "metric_learning.png"

    df = load_features(input_path)
    cov, X_transformed = fit_metric(df)
    dist = squareform(pdist(X_transformed, metric="euclidean"))
    nl_ids = df["nl_id"].to_numpy()

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    plot_grouped_distance_heatmap(axes[0], dist, nl_ids)
    plot_containment_scatter(axes[1], df)
    plot_within_vs_cross_distance(axes[2], dist, nl_ids)
    fig.suptitle(f"Covariance (Mahalanobis baseline) metric over {len(df)} :FORMALIZES instances", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Wrote figure to {out_path}")


if __name__ == "__main__":
    main()
