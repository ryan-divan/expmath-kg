"""
Fit a baseline Mahalanobis (Covariance) metric on the Family A + Family C
feature table produced by get_features.py, and visualize it.

Only the metric-facing columns are used -- excludes diff_text and
depcount_signeddiff (directional, reserved for a future direction-analysis
step) and jaccard_text (diagnostic-only), per the conventions documented in
metriclearning/features_metadata.md. Also excludes the raw, unnormalized
get_pairs.py bonus columns (fl_dependency_*, fl_group_size, nl_contains_*)
since those haven't been normalized yet. Additionally includes every
nl_subkind_*/fl_kind_* one-hot column present in the input CSV (see
get_features.py's discover_categorical_columns()) -- these are detected by
column-name prefix rather than named literally, since the discovered
kind/subkind vocabulary (and thus the exact column names) varies with
whatever datasets are currently configured.

Usage: python metric_learning.py [features.csv] [-o metric_learning.png]
       python metric_learning.py [features.csv] --triplets triplet_labels.jsonl

The --triplets flag additionally fits metric_learn.SCML on (anchor, closer,
farther) triplets labeled by label_triplets.py's GUI, and compares it against
the Covariance baseline -- see load_triplets()/fit_scml() below.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import metric_learn
import metric_learn._util as _metric_learn_util
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.utils.validation import check_array as _sklearn_check_array

# Compatibility shim: metric_learn 0.7.0 (its latest release) calls
# check_array(force_all_finite=...), a kwarg current scikit-learn renamed to
# ensure_all_finite -- metric_learn otherwise raises TypeError on any fit()
# call. Patching metric_learn._util.check_array (not sklearn's own function)
# since metric_learn imported it by reference at its own module-load time;
# patching sklearn.utils.check_array after that point wouldn't reach
# metric_learn's already-bound copy. Local to this script only -- doesn't
# touch the shared scikit-learn install. Remove once metric_learn ships a
# release using the new kwarg name itself.
def _check_array_compat(*args, **kwargs):
    if "force_all_finite" in kwargs:
        kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
    return _sklearn_check_array(*args, **kwargs)


_metric_learn_util.check_array = _check_array_compat

# Reference: every column get_features.py can produce (BASE_OUTPUT_COLUMNS
# there, plus the dynamically-discovered nl_subkind_*/fl_kind_* dummy
# columns), for whoever is editing the list below. Keep in sync with
# get_features.py if columns are added/renamed there.
#
#   identifiers (not features):
#     instance_id, nl_id, fl_id
#   already in METRIC_FACING_COLUMNS below:
#     nl_indeg, fl_indeg, indeg_ratio, indeg_ratio_raw, nl_depcount,
#     fl_depcount_total, fl_depcount_project, nl_depcount_pct,
#     fl_depcount_project_pct, depcount_absdiff, c_NL_to_FL, c_FL_to_NL,
#     sum_text, absdiff_text
#   excluded on purpose (see module docstring above):
#     depcount_signeddiff, diff_text  -- directional, reserved for a future
#       direction-analysis step
#     jaccard_text  -- diagnostic-only
#     fl_dependency_indegree, fl_dependency_outdegree, fl_group_size,
#     nl_contains_indegree, nl_contains_outdegree, nl_contains_node_count
#       -- raw get_pairs.py bonus columns, not yet normalized
#   included dynamically, not listed here (see metric_facing_columns()):
#     nl_subkind_*, fl_kind_*  -- one-hot kind/subkind dummy columns;
#       exact names vary per corpus, so they're detected by prefix instead
#       of being enumerable ahead of time
METRIC_FACING_COLUMNS = [
    "nl_indeg", "fl_indeg",
    "nl_depcount", "fl_depcount_project",
    "c_NL_to_FL", "c_FL_to_NL",
    "fl_dependency_indegree", "fl_dependency_outdegree",
]


def metric_facing_columns(df):
    """METRIC_FACING_COLUMNS plus every discovered nl_subkind_*/fl_kind_*
    one-hot column -- detected by prefix since get_features.py's discovered
    kind/subkind vocabulary (and thus the exact column names) varies with
    whatever datasets are currently configured, see discover_categorical_columns()."""
    dummy_columns = sorted(c for c in df.columns if c.startswith("nl_subkind_") or c.startswith("fl_kind_"))
    return METRIC_FACING_COLUMNS + dummy_columns


def load_features(path):
    df = pd.read_csv(path)
    columns = metric_facing_columns(df)
    before = len(df)
    df = df.dropna(subset=columns).reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped} row(s) with NaN in metric-facing columns (empty token-set instances).")
    return df, columns


def fit_metric(df, columns):
    X = df[columns].to_numpy(dtype=float)
    cov = metric_learn.Covariance().fit(X)
    return cov, cov.transform(X)


def load_triplets(path, df, columns):
    """
    Read label_triplets.py's JSONL output (one {anchor_instance_id,
    b_instance_id, c_instance_id, choice} record per line) and map each
    non-skipped label onto rows of df by instance_id, in metric_learn's
    native triplet order: (anchor, closer/positive, farther/negative).

    Returns an (n, 3, len(columns)) array -- metric_learn.SCML's direct
    fit(triplets) input, no preprocessor/index indirection needed.
    """
    id_to_row = {instance_id: i for i, instance_id in enumerate(df["instance_id"])}
    X = df[columns].to_numpy(dtype=float)

    row_triples = []
    skipped_unknown = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record["choice"] == "skip":
                continue
            anchor_id = record["anchor_instance_id"]
            if record["choice"] == "B":
                positive_id, negative_id = record["b_instance_id"], record["c_instance_id"]
            else:
                positive_id, negative_id = record["c_instance_id"], record["b_instance_id"]

            if anchor_id not in id_to_row or positive_id not in id_to_row or negative_id not in id_to_row:
                skipped_unknown += 1
                continue
            row_triples.append((id_to_row[anchor_id], id_to_row[positive_id], id_to_row[negative_id]))

    if skipped_unknown:
        print(f"Skipped {skipped_unknown} triplet(s) referencing instance ids not in {path}")

    if not row_triples:
        return np.empty((0, 3, X.shape[1]))
    return X[np.array(row_triples)]


def split_triplets(triplets, test_fraction, random_state=0):
    rng = np.random.RandomState(random_state)
    idx = rng.permutation(len(triplets))
    n_test = max(1, int(round(len(triplets) * test_fraction)))
    return triplets[idx[n_test:]], triplets[idx[:n_test]]


def fit_scml(triplets, **kwargs):
    kwargs.setdefault("random_state", 0)
    return metric_learn.SCML(**kwargs).fit(triplets)


def triplet_satisfaction(transform, triplets):
    """Fraction of (anchor, closer, farther) triplets where the embedding
    respects d(anchor, closer) < d(anchor, farther)."""
    if len(triplets) == 0:
        return float("nan")
    n, _, n_features = triplets.shape
    embedded = transform(triplets.reshape(-1, n_features)).reshape(n, 3, -1)
    d_pos = np.linalg.norm(embedded[:, 0] - embedded[:, 1], axis=1)
    d_neg = np.linalg.norm(embedded[:, 0] - embedded[:, 2], axis=1)
    return float(np.mean(d_pos < d_neg))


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


def save_baseline_figure(df, dist, nl_ids, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    plot_grouped_distance_heatmap(axes[0], dist, nl_ids)
    plot_containment_scatter(axes[1], df)
    plot_within_vs_cross_distance(axes[2], dist, nl_ids)
    fig.suptitle(f"Covariance (Mahalanobis baseline) metric over {len(df)} :FORMALIZES instances", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Wrote figure to {out_path}")


def save_comparison_figure(df, dist_cov, dist_scml, nl_ids, out_path, caption):
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    plot_grouped_distance_heatmap(axes[0, 0], dist_cov, nl_ids)
    plot_containment_scatter(axes[0, 1], df)
    plot_within_vs_cross_distance(axes[0, 2], dist_cov, nl_ids)
    plot_grouped_distance_heatmap(axes[1, 0], dist_scml, nl_ids)
    plot_containment_scatter(axes[1, 1], df)
    plot_within_vs_cross_distance(axes[1, 2], dist_scml, nl_ids)

    axes[0, 0].set_ylabel("Covariance (baseline)\n" + axes[0, 0].get_ylabel())
    axes[1, 0].set_ylabel("SCML (triplet-supervised)\n" + axes[1, 0].get_ylabel())
    axes[0, 1].set_title(axes[0, 1].get_title() + "\n(metric-independent -- same both rows)")
    axes[1, 1].set_title(axes[1, 1].get_title() + "\n(metric-independent -- same both rows)")

    fig.suptitle(
        f"Covariance baseline vs. SCML triplet-supervised metric over {len(df)} :FORMALIZES instances\n{caption}",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Wrote figure to {out_path}")
    print(caption)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default="metriclearning/features.csv")
    parser.add_argument("-o", "--output", help="Path to write the figure (default: <input dir>/metric_learning.png)")
    parser.add_argument(
        "--triplets",
        help="Path to label_triplets.py's JSONL output. If given, also fits metric_learn.SCML "
        "on the labeled (anchor, closer, farther) triplets and compares it against the "
        "Covariance baseline.",
    )
    parser.add_argument(
        "--test-fraction", type=float, default=0.2,
        help="Fraction of usable triplets held out for evaluation, when there are >= 20 usable "
        "triplets (default: 0.2). Below that, all triplets are used for both fitting and "
        "reporting (in-sample only -- too little data yet for a meaningful held-out split).",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    out_path = Path(args.output) if args.output else input_path.parent / "metric_learning.png"

    df, columns = load_features(input_path)
    cov, X_transformed = fit_metric(df, columns)
    dist = squareform(pdist(X_transformed, metric="euclidean"))
    nl_ids = df["nl_id"].to_numpy()

    if not args.triplets:
        save_baseline_figure(df, dist, nl_ids, out_path)
        return

    triplets = load_triplets(Path(args.triplets), df, columns)
    n_triplets = len(triplets)
    print(f"Loaded {n_triplets} usable (anchor, closer, farther) triplets from {args.triplets}")

    # metric_learn.SCML's default 'triplet_diffs' basis needs at least as many
    # triplets as features to generate a basis at all (it raises otherwise);
    # this also covers the n_triplets == 0 case.
    min_triplets = len(columns)
    if n_triplets < min_triplets:
        print(
            f"Need at least {min_triplets} usable triplets to fit SCML (have {n_triplets}) -- "
            "falling back to the Covariance-only baseline. Label more triplets with "
            "label_triplets.py and re-run."
        )
        save_baseline_figure(df, dist, nl_ids, out_path)
        return

    if n_triplets >= 20:
        train_triplets, test_triplets = split_triplets(triplets, args.test_fraction)
        in_sample_only = False
    else:
        train_triplets, test_triplets = triplets, triplets
        in_sample_only = True
        print(f"Only {n_triplets} usable triplets (< 20) -- fitting SCML in-sample only; label more for a held-out split.")

    scml = fit_scml(train_triplets)
    X_scml = scml.transform(df[columns].to_numpy(dtype=float))
    dist_scml = squareform(pdist(X_scml, metric="euclidean"))

    cov_train_acc = triplet_satisfaction(cov.transform, train_triplets)
    scml_train_acc = triplet_satisfaction(scml.transform, train_triplets)

    if in_sample_only:
        caption = (
            f"Triplet-satisfaction accuracy (in-sample, n={n_triplets}, too few for a held-out "
            f"split): Covariance {cov_train_acc:.1%}  vs.  SCML {scml_train_acc:.1%}"
        )
    else:
        cov_test_acc = triplet_satisfaction(cov.transform, test_triplets)
        scml_test_acc = triplet_satisfaction(scml.transform, test_triplets)
        caption = (
            f"Triplet-satisfaction accuracy -- train (n={len(train_triplets)}): Covariance "
            f"{cov_train_acc:.1%} / SCML {scml_train_acc:.1%}   |   held-out test "
            f"(n={len(test_triplets)}): Covariance {cov_test_acc:.1%} / SCML {scml_test_acc:.1%}"
        )

    save_comparison_figure(df, dist, dist_scml, nl_ids, out_path, caption)


if __name__ == "__main__":
    main()
