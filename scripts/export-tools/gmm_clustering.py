"""
Gaussian-mixture clustering over the same Family A + Family C feature columns
that metric_learning.py fits its Mahalanobis metric on (metric_facing_columns()
via metric_learning.load_features()), so the two analyses are directly
comparable column-for-column.

The mixture-selection machinery itself is reused from nlfl.cluster: fit every
(n_components, covariance_type) combination, score each by BIC, an ICL variant
(BIC + assignment-entropy penalty), held-out log-likelihood on folds grouped by
nl_id, and label stability (adjusted Rand index) across five random seeds, then
pick the best-ICL fit among those clearing a stability floor -- a partition only
one criterion likes is reported as unstable (selected: null) rather than
presented as a finding. A Dirichlet-process mixture is fit alongside as an
independent check on whether the chosen component count reflects real structure
or is an artifact of the search grid.

One difference from nlfl.cluster.run(): this feature table (get_features.py's
output) carries no source_database/fl_kind/fl_name string columns -- only the
fl_kind_*/nl_subkind_* one-hot dummies -- so cluster characterization reports
nl_id/fl_id examples instead of the fl_name/fl_kind/source_database tallies
nlfl.cluster.characterize() produces for its own (differently-shaped) export.

Also unlike metric_learning.py, which fits Covariance directly on the raw
feature columns, this script standardizes, median-imputes, and PCA-reduces
first (nlfl.cluster's preprocessor) -- fitting a full-covariance Gaussian
mixture on ~30 correlated raw columns (jaccard/dice of the same multiset are
near-duplicates by construction) is not numerically stable the way a single
Mahalanobis whitening is.

Usage: python gmm_clustering.py [features.csv] [-o gmm_clusters.json] [--max-components 8]
       python gmm_clustering.py [features.csv] --plot [--plot-output gmm_clusters.png]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.impute import SimpleImputer
from sklearn.mixture import GaussianMixture

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nlfl.cluster import (  # noqa: E402
    Dataset,
    _preprocessor,
    dirichlet_process,
    label_alignment,
    select_mixture,
    sweep_mixtures,
)

from metric_learning import load_features  # noqa: E402


def build_dataset(df, columns: list[str]) -> Dataset:
    """Wrap metric_learning.py's loaded (df, columns) as an nlfl.cluster.Dataset.

    Every row here is an asserted :FORMALIZES instance -- get_features.py's
    export carries no negative-labeled rows -- so labels is uniformly
    "positive"; it exists only so this can pass through nlfl.cluster's
    sweep/select/dirichlet functions unmodified.
    """
    return Dataset(
        features=df[columns].to_numpy(dtype=float),
        names=tuple(columns),
        groups=df["nl_id"].astype(str).to_numpy(),
        labels=np.full(len(df), "positive", dtype=object),
        rows=tuple(df.to_dict("records")),
    )


def characterize(dataset: Dataset, assignments: np.ndarray, *, top: int = 6) -> list[dict[str, Any]]:
    """Describe each cluster by its most-deviant features, in standard-deviation
    units, plus a few example (nl_id, fl_id) pairs -- the identifying metadata
    this feature table actually carries."""
    imputed = SimpleImputer(strategy="median").fit_transform(dataset.features)
    overall_mean = imputed.mean(axis=0)
    overall_std = imputed.std(axis=0)
    overall_std[overall_std == 0] = 1.0

    summaries: list[dict[str, Any]] = []
    for label in sorted(set(assignments.tolist())):
        mask = assignments == label
        member_rows = [r for r, keep in zip(dataset.rows, mask) if keep]
        deviation = (imputed[mask].mean(axis=0) - overall_mean) / overall_std
        order = np.argsort(-np.abs(deviation))[:top]
        summaries.append({
            "cluster": int(label),
            "size": int(mask.sum()),
            "distinctive": [
                {"feature": dataset.names[i], "z": round(float(deviation[i]), 3)}
                for i in order
            ],
            "examples": [
                {"nl_id": r.get("nl_id"), "fl_id": r.get("fl_id")}
                for r in member_rows[:5]
            ],
        })
    return summaries


def run(input_path: Path, *, max_components: int = 8, seed: int = 0):
    """Returns (result, df, reduced): result is the JSON-serializable summary;
    df/reduced are handed back too since save_plot() needs the same PCA
    coordinates and source rows without recomputing them."""
    df, columns = load_features(input_path)
    dataset = build_dataset(df, columns)

    preprocessor = _preprocessor(seed=seed)
    reduced = preprocessor.fit_transform(dataset.features)
    explained = float(preprocessor.named_steps["pca"].explained_variance_ratio_.sum())

    fits = sweep_mixtures(reduced, dataset.groups, max_components=max_components)
    selected = select_mixture(fits)

    clusters: list[dict[str, Any]] = []
    assignments: list[int] = []
    if selected is not None:
        model = GaussianMixture(
            n_components=selected.n_components, covariance_type=selected.covariance_type,
            random_state=seed, reg_covar=1e-4, max_iter=500, n_init=3)
        labels = model.fit_predict(reduced)
        clusters = characterize(dataset, labels)
        assignments = [int(a) for a in labels]

    # Alignment against the only categorical metadata this feature table
    # carries (reconstructed from the one-hot fl_kind_*/nl_subkind_* dummies) --
    # an interpretability check on whether the mixture is separating by
    # kind/subkind rather than by the relationship structure it was fit to find.
    alignment: dict[str, dict[str, Any]] = {}
    if selected is not None:
        assignment_array = np.array(assignments)
        for label, prefix in (("fl_kind", "fl_kind_"), ("nl_subkind", "nl_subkind_")):
            category = derive_category(df, prefix)
            if category is not None and len(set(category.tolist())) > 1:
                alignment[label] = label_alignment(assignment_array, category)

    result = {
        "n_pairs": int(dataset.features.shape[0]),
        "n_features": int(dataset.features.shape[1]),
        "feature_names": list(dataset.names),
        "pca_components": int(reduced.shape[1]),
        "pca_variance": round(explained, 4),
        "sweep": [f.to_dict() for f in fits],
        "selected": selected.to_dict() if selected else None,
        "clusters": clusters,
        "dirichlet_process": dirichlet_process(reduced, seed=seed),
        "alignment": alignment,
        "assignments": assignments,
    }
    return result, df, reduced


def derive_category(df, prefix: str) -> np.ndarray | None:
    """Reconstruct the original nl_subkind/fl_kind value from get_features.py's
    one-hot dummy columns (get_features.py drops one reference level per group,
    so those rows have no dummy set to 1 -- they're labeled "(reference)")."""
    columns = [c for c in df.columns if c.startswith(prefix)]
    if not columns:
        return None
    labels = np.full(len(df), "(reference)", dtype=object)
    for column in columns:
        labels[df[column].to_numpy() == 1] = column[len(prefix):]
    return labels


def plot_within_vs_cross_distance(ax, reduced: np.ndarray, assignments: np.ndarray) -> None:
    """Pairwise Euclidean distance in the full PCA-reduced space (not just the
    PC1/PC2 shown in the scatter panels), split by whether the pair shares a
    cluster -- a 2D scatter can look separated or muddled by which two of the
    13 PCA dimensions happen to get plotted; this measures separation in the
    space the mixture actually fit on, directly."""
    dist = squareform(pdist(reduced, metric="euclidean"))
    upper = np.triu_indices(len(assignments), k=1)
    same = assignments[upper[0]] == assignments[upper[1]]
    within, cross = dist[upper][same], dist[upper][~same]

    ax.boxplot([within, cross],
              tick_labels=[f"within cluster\n(n={len(within)})", f"cross cluster\n(n={len(cross)})"])
    ax.set_title("Pairwise distance (PCA space):\nwithin vs. across cluster")
    ax.set_ylabel(f"Euclidean distance ({reduced.shape[1]}-dim PCA space)")


def save_plot(reduced: np.ndarray, assignments: np.ndarray, df, out_path: Path) -> None:
    """PCA scatter colored by GMM component, the same points colored by
    fl_kind (or nl_subkind, if no fl_kind_* columns are present) -- the only
    categorical metadata this feature table carries, so this is the closest
    analogue to run_gmm.py's component-vs-project comparison plot -- and a
    within-vs-cross-cluster pairwise distance boxplot, since the first two
    panels only show 2 of the reduced space's dimensions and can misrepresent
    how separated the clusters actually are."""
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))

    scatter = axes[0].scatter(reduced[:, 0], reduced[:, 1], c=assignments,
                              cmap="tab10", s=24, alpha=0.8, edgecolor="none")
    axes[0].set_title(f"GMM components ({len(set(assignments.tolist()))})")
    fig.colorbar(scatter, ax=axes[0], label="component")

    color_label = "fl_kind"
    color_by = derive_category(df, "fl_kind_")
    if color_by is None:
        color_label = "nl_subkind"
        color_by = derive_category(df, "nl_subkind_")

    if color_by is not None:
        for value in sorted(set(color_by.tolist())):
            mask = color_by == value
            axes[1].scatter(reduced[mask, 0], reduced[mask, 1], label=value, s=24, alpha=0.75)
        axes[1].legend(fontsize=7, loc="best")
        axes[1].set_title(f"colored by {color_label}")
    else:
        axes[1].scatter(reduced[:, 0], reduced[:, 1], s=24, alpha=0.75, color="gray")
        axes[1].set_title("no fl_kind_*/nl_subkind_* columns found")

    for ax in axes[:2]:
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")

    plot_within_vs_cross_distance(axes[2], reduced, assignments)

    fig.suptitle(f"GMM clustering over metric_learning.py's feature columns ({len(df)} pairs)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote figure to {out_path}")


def print_summary(result: dict[str, Any]) -> None:
    print(f"pairs clustered        {result['n_pairs']}")
    print(f"features used          {result['n_features']} (metric_learning.py's metric-facing columns)")
    print(f"PCA components         {result['pca_components']} ({result['pca_variance']:.1%} variance)")
    print()
    selected = result["selected"]
    if selected:
        print(f"selected mixture       {selected['n_components']} components, {selected['covariance_type']} covariance")
        print(f"  ICL                  {selected['icl']:.0f}")
        print(f"  BIC                  {selected['bic']:.0f}")
        print(f"  held-out loglik      {selected['heldout_loglik']:.3f}")
        print(f"  seed stability (ARI) {selected['stability_ari']:.3f}")
        silhouette = selected["silhouette"]
        print(f"  silhouette           {silhouette:.3f}" if silhouette is not None else "  silhouette           n/a")
        davies_bouldin = selected["davies_bouldin"]
        print(f"  Davies-Bouldin       {davies_bouldin:.3f} (lower better)"
              if davies_bouldin is not None else "  Davies-Bouldin       n/a")
        calinski_harabasz = selected["calinski_harabasz"]
        print(f"  Calinski-Harabasz    {calinski_harabasz:.1f} (higher better)"
              if calinski_harabasz is not None else "  Calinski-Harabasz    n/a")
        print(f"  sizes                {selected['sizes']}")
    else:
        print("no mixture met the stability floor -- see the sweep in the output JSON")
    dirichlet = result["dirichlet_process"]
    print()
    print(f"Dirichlet-process check  {dirichlet['occupied_components']} of "
          f"{dirichlet['max_components']} components occupied, "
          f"largest weight {dirichlet['largest_weight']:.2f}")
    if dirichlet.get("saturated"):
        print("  -> saturated: the density has no separated modes, so read the partition as a coarse cut")
    alignment = result.get("alignment") or {}
    if alignment:
        print()
        for field_name, scores in alignment.items():
            print(f"alignment vs {field_name:<12} purity {scores['purity']:.3f}  "
                  f"NMI {scores['nmi']:.3f}  ({scores['n_categories']} categories)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default="metriclearning/features.csv")
    parser.add_argument("-o", "--output", help="Path to write the JSON result (default: <input dir>/gmm_clusters.json)")
    parser.add_argument("--max-components", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot", action="store_true",
                        help="Also write a PCA scatter figure (default path: <input dir>/gmm_clusters.png)")
    parser.add_argument("--plot-output", help="Path for the figure (implies --plot)")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_path = Path(args.output) if args.output else input_path.parent / "gmm_clusters.json"

    result, df, reduced = run(input_path, max_components=args.max_components, seed=args.seed)
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Wrote {out_path}")
    print()
    print_summary(result)

    if args.plot or args.plot_output:
        if result["selected"] is None:
            print("\nno mixture met the stability floor -- skipping plot (nothing to color by)")
        else:
            plot_path = Path(args.plot_output) if args.plot_output else input_path.parent / "gmm_clusters.png"
            save_plot(reduced, np.array(result["assignments"]), df, plot_path)


if __name__ == "__main__":
    main()
