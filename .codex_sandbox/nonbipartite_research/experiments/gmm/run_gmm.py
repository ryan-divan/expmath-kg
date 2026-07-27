"""Dedicated label-free Gaussian-mixture study for hard NL--FL pairs.

This script never reads the legacy triplet-label files.  Model selection uses
only likelihood criteria, NL-group-held-out likelihood, resampling stability,
and metadata leakage diagnostics.
"""

from __future__ import annotations

import json
import math
import os
import sys
import warnings
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
sys.path.insert(0, str(EXPERIMENTS))

import run_experiments as base  # noqa: E402


SEED = 20260724
REG_COVAR = 1e-3
np.random.seed(SEED)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*did not converge.*")

REPRESENTATIONS = ["multiview_relative", "alignment_only", "graph_lean", "multiview_hybrid"]
PCA_DIMS = [4, 8, 12]
COVARIANCE_TYPES = ["diag", "tied", "full"]
K_VALUES = range(1, 7)


def markdown_table(frame: pd.DataFrame, columns: list[str] | None = None) -> str:
    data = frame[columns] if columns else frame
    headers = [str(column) for column in data.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in data.itertuples(index=False, name=None):
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(f"{float(value):.4f}" if np.isfinite(value) else "NA")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def transformed_pair(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    blocks: dict[str, list[str]],
    pca_dim: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    selected = set(columns)
    train_parts = []
    test_parts = []
    for block_columns in blocks.values():
        cols = [column for column in block_columns if column in selected and train[column].nunique() > 1]
        if not cols:
            continue
        scaler = StandardScaler().fit(train[cols].astype(float))
        divisor = math.sqrt(len(cols))
        train_parts.append(scaler.transform(train[cols].astype(float)) / divisor)
        test_parts.append(scaler.transform(test[cols].astype(float)) / divisor)
    raw_train = np.hstack(train_parts)
    raw_test = np.hstack(test_parts)
    dimension = min(pca_dim, raw_train.shape[1], len(raw_train) - 1)
    pca = PCA(n_components=dimension, random_state=SEED).fit(raw_train)
    return pca.transform(raw_train), pca.transform(raw_test), float(pca.explained_variance_ratio_.sum())


def full_matrix(
    frame: pd.DataFrame,
    columns: list[str],
    blocks: dict[str, list[str]],
    pca_dim: int,
) -> tuple[np.ndarray, float]:
    selected = set(columns)
    parts = []
    for block_columns in blocks.values():
        cols = [column for column in block_columns if column in selected and frame[column].nunique() > 1]
        if not cols:
            continue
        scaler = StandardScaler().fit(frame[cols].astype(float))
        parts.append(scaler.transform(frame[cols].astype(float)) / math.sqrt(len(cols)))
    raw = np.hstack(parts)
    dimension = min(pca_dim, raw.shape[1], len(raw) - 1)
    pca = PCA(n_components=dimension, random_state=SEED).fit(raw)
    return pca.transform(raw), float(pca.explained_variance_ratio_.sum())


def fit_gmm(x: np.ndarray, k: int, covariance: str, seed: int, n_init: int = 8) -> GaussianMixture:
    return GaussianMixture(
        n_components=k,
        covariance_type=covariance,
        reg_covar=REG_COVAR,
        n_init=n_init,
        max_iter=1000,
        init_params="kmeans",
        random_state=seed,
    ).fit(x)


def responsibility_entropy(probabilities: np.ndarray) -> np.ndarray:
    return -np.sum(xlogy(probabilities, probabilities), axis=1)


def component_sizes(labels: np.ndarray, k: int) -> list[int]:
    counts = np.bincount(labels, minlength=k)
    return [int(value) for value in counts]


def build_matrices(
    hard: pd.DataFrame,
    blocks: dict[str, list[str]],
    representations: dict[str, list[str]],
) -> tuple[dict, dict]:
    full = {}
    folds = {}
    splitter = GroupKFold(n_splits=5)
    groups = hard["group_id"].to_numpy()
    for representation in REPRESENTATIONS:
        columns = representations[representation]
        for pca_dim in PCA_DIMS:
            key = (representation, pca_dim)
            full[key] = full_matrix(hard, columns, blocks, pca_dim)
            fold_items = []
            for train_idx, test_idx in splitter.split(hard, groups=groups):
                train_x, test_x, variance = transformed_pair(
                    hard.iloc[train_idx], hard.iloc[test_idx], columns, blocks, pca_dim
                )
                fold_items.append((train_idx, test_idx, train_x, test_x, variance))
            folds[key] = fold_items
    return full, folds


def run_grid(
    hard: pd.DataFrame,
    full_matrices: dict,
    fold_matrices: dict,
) -> pd.DataFrame:
    rows = []
    for representation in REPRESENTATIONS:
        for pca_dim in PCA_DIMS:
            x, variance = full_matrices[(representation, pca_dim)]
            actual_dim = x.shape[1]
            for covariance in COVARIANCE_TYPES:
                for k in K_VALUES:
                    try:
                        model = fit_gmm(x, k, covariance, SEED + 100 * k, n_init=10)
                        probabilities = model.predict_proba(x)
                        labels = probabilities.argmax(axis=1)
                        entropy = responsibility_entropy(probabilities)
                        sizes = component_sizes(labels, k)
                        fold_scores = []
                        fold_scores_per_dim = []
                        converged_folds = 0
                        for fold_number, (_, _, train_x, test_x, _) in enumerate(
                            fold_matrices[(representation, pca_dim)]
                        ):
                            fold_model = fit_gmm(
                                train_x,
                                k,
                                covariance,
                                SEED + 1000 * fold_number + k,
                                n_init=3,
                            )
                            score = float(fold_model.score(test_x))
                            fold_scores.append(score)
                            fold_scores_per_dim.append(score / actual_dim)
                            converged_folds += int(fold_model.converged_)
                        total_entropy = float(entropy.sum())
                        rows.append(
                            {
                                "representation": representation,
                                "pca_dim": pca_dim,
                                "actual_dim": actual_dim,
                                "explained_variance": variance,
                                "covariance": covariance,
                                "k": k,
                                "bic": float(model.bic(x)),
                                "aic": float(model.aic(x)),
                                "icl": float(model.bic(x) + 2 * total_entropy),
                                "mean_loglik": float(model.score(x)),
                                "cv_loglik": float(np.mean(fold_scores)),
                                "cv_loglik_std": float(np.std(fold_scores, ddof=1)),
                                "cv_loglik_per_dim": float(np.mean(fold_scores_per_dim)),
                                "cv_loglik_per_dim_std": float(np.std(fold_scores_per_dim, ddof=1)),
                                "mean_entropy": float(entropy.mean()),
                                "normalized_entropy": float(entropy.mean() / math.log(k)) if k > 1 else 0.0,
                                "mean_max_probability": float(probabilities.max(axis=1).mean()),
                                "decisive_fraction_080": float((probabilities.max(axis=1) >= 0.8).mean()),
                                "component_sizes": json.dumps(sizes),
                                "min_component_size": min(sizes),
                                "max_component_size": max(sizes),
                                "effective_components_002": int((model.weights_ >= 0.02).sum()),
                                "converged": bool(model.converged_),
                                "converged_folds": converged_folds,
                            }
                        )
                    except Exception as exc:
                        rows.append(
                            {
                                "representation": representation,
                                "pca_dim": pca_dim,
                                "actual_dim": actual_dim,
                                "explained_variance": variance,
                                "covariance": covariance,
                                "k": k,
                                "error": str(exc),
                            }
                        )
    result = pd.DataFrame(rows)
    baselines = result[result["k"] == 1][
        ["representation", "pca_dim", "covariance", "bic", "icl", "cv_loglik", "cv_loglik_per_dim"]
    ].rename(
        columns={
            "bic": "bic_k1",
            "icl": "icl_k1",
            "cv_loglik": "cv_loglik_k1",
            "cv_loglik_per_dim": "cv_loglik_per_dim_k1",
        }
    )
    result = result.merge(baselines, on=["representation", "pca_dim", "covariance"], how="left")
    result["delta_bic_vs_k1"] = result["bic_k1"] - result["bic"]
    result["delta_icl_vs_k1"] = result["icl_k1"] - result["icl"]
    result["delta_cv_vs_k1"] = result["cv_loglik"] - result["cv_loglik_k1"]
    result["delta_cv_per_dim_vs_k1"] = result["cv_loglik_per_dim"] - result["cv_loglik_per_dim_k1"]
    return result


def candidate_indices(grid: pd.DataFrame) -> list[int]:
    chosen = set()
    valid = grid[grid["error"].isna()] if "error" in grid else grid
    group_columns = ["representation", "pca_dim", "covariance"]
    for _, group in valid.groupby(group_columns):
        chosen.add(int(group["bic"].idxmin()))
        chosen.add(int(group["icl"].idxmin()))
        chosen.add(int(group["cv_loglik"].idxmax()))
    main = valid[(valid["representation"] == "multiview_relative") & (valid["k"] > 1)]
    chosen.update(int(value) for value in main.nlargest(12, "delta_bic_vs_k1").index)
    chosen.update(int(value) for value in main.nlargest(12, "delta_cv_per_dim_vs_k1").index)
    return sorted(chosen)


def resampling_diagnostics(
    grid: pd.DataFrame,
    indices: list[int],
    hard: pd.DataFrame,
    full_matrices: dict,
    fold_matrices: dict,
    blocks: dict[str, list[str]],
    representations: dict[str, list[str]],
) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(SEED)
    unique_groups = hard["group_id"].unique()
    for index in indices:
        config = grid.loc[index]
        representation = str(config["representation"])
        pca_dim = int(config["pca_dim"])
        covariance = str(config["covariance"])
        k = int(config["k"])
        x, _ = full_matrices[(representation, pca_dim)]
        base_model = fit_gmm(x, k, covariance, SEED, n_init=15)
        probabilities = base_model.predict_proba(x)
        labels = probabilities.argmax(axis=1)

        seed_aris = []
        for seed in range(8):
            alternate = fit_gmm(x, k, covariance, SEED + 37 * seed + 1, n_init=3).predict(x)
            seed_aris.append(adjusted_rand_score(labels, alternate))

        subsample_aris = []
        for repeat in range(20):
            selected_groups = set(
                rng.choice(unique_groups, size=max(k + 2, int(0.8 * len(unique_groups))), replace=False)
            )
            subset = np.array([i for i, group in enumerate(hard["group_id"]) if group in selected_groups])
            model = fit_gmm(x[subset], k, covariance, SEED + repeat, n_init=5)
            subsample_aris.append(adjusted_rand_score(labels, model.predict(x)))

        project_scores = {}
        project_deltas = {}
        columns = representations[representation]
        for project in sorted(hard["source_database"].unique()):
            train = hard[hard["source_database"] != project]
            test = hard[hard["source_database"] == project]
            if len(test) < k + 2:
                continue
            train_x, test_x, _ = transformed_pair(train, test, columns, blocks, pca_dim)
            held = fit_gmm(train_x, k, covariance, SEED, n_init=8)
            null = fit_gmm(train_x, 1, covariance, SEED, n_init=8)
            project_scores[project] = float(held.score(test_x) / test_x.shape[1])
            project_deltas[project] = float((held.score(test_x) - null.score(test_x)) / test_x.shape[1])

        group_components = hard.assign(component=labels).groupby("group_id")["component"].nunique()
        sizes = component_sizes(labels, k)
        rows.append(
            {
                "grid_index": int(index),
                "representation": representation,
                "pca_dim": pca_dim,
                "covariance": covariance,
                "k": k,
                "seed_ari": float(np.mean(seed_aris)),
                "seed_ari_min": float(np.min(seed_aris)),
                "subsample_ari": float(np.mean(subsample_aris)),
                "subsample_ari_min": float(np.min(subsample_aris)),
                "project_nmi": float(normalized_mutual_info_score(hard["source_database"], labels)),
                "topology_nmi": float(normalized_mutual_info_score(hard["category"], labels)),
                "group_size_nmi": float(normalized_mutual_info_score(hard["fl_group_size"], labels)),
                "mixed_group_fraction": float((group_components > 1).mean()),
                "component_sizes_refit": json.dumps(sizes),
                "min_component_size_refit": min(sizes),
                "mean_max_probability_refit": float(probabilities.max(axis=1).mean()),
                "decisive_fraction_080_refit": float((probabilities.max(axis=1) >= 0.8).mean()),
                "leave_project_loglik_per_dim": json.dumps(project_scores, sort_keys=True),
                "leave_project_delta_vs_k1_per_dim": json.dumps(project_deltas, sort_keys=True),
                "mean_leave_project_delta_vs_k1_per_dim": float(np.mean(list(project_deltas.values())))
                if project_deltas
                else np.nan,
            }
        )
    refined = pd.DataFrame(rows).merge(
        grid.reset_index().rename(columns={"index": "grid_index"}), on=["grid_index", "representation", "pca_dim", "covariance", "k"]
    )
    refined["selection_score"] = (
        0.20 * np.tanh(refined["delta_bic_vs_k1"] / 100.0)
        + 0.20 * np.tanh(8.0 * refined["delta_cv_per_dim_vs_k1"])
        + 0.15 * np.tanh(8.0 * refined["mean_leave_project_delta_vs_k1_per_dim"].fillna(-1))
        + 0.15 * refined["seed_ari"]
        + 0.15 * refined["subsample_ari"]
        + 0.10 * refined["decisive_fraction_080_refit"]
        - 0.05 * refined["project_nmi"]
    )
    return refined


def run_bayesian_gmm(hard: pd.DataFrame, full_matrices: dict) -> pd.DataFrame:
    rows = []
    for pca_dim in PCA_DIMS:
        x, variance = full_matrices[("multiview_relative", pca_dim)]
        for covariance in ["diag", "full"]:
            for prior in [0.01, 0.1, 1.0, 10.0]:
                seed_labels = []
                seed_effective = []
                scores = []
                weights = None
                for seed in range(6):
                    model = BayesianGaussianMixture(
                        n_components=8,
                        covariance_type=covariance,
                        weight_concentration_prior_type="dirichlet_process",
                        weight_concentration_prior=prior,
                        reg_covar=REG_COVAR,
                        n_init=3,
                        max_iter=2000,
                        random_state=SEED + seed,
                    ).fit(x)
                    labels = model.predict(x)
                    seed_labels.append(labels)
                    seed_effective.append(int((model.weights_ >= 0.02).sum()))
                    scores.append(float(model.score(x)))
                    if seed == 0:
                        weights = model.weights_
                aris = [
                    adjusted_rand_score(seed_labels[a], seed_labels[b])
                    for a in range(len(seed_labels))
                    for b in range(a + 1, len(seed_labels))
                ]
                rows.append(
                    {
                        "pca_dim": pca_dim,
                        "explained_variance": variance,
                        "covariance": covariance,
                        "weight_prior": prior,
                        "mean_effective_components_002": float(np.mean(seed_effective)),
                        "effective_component_range": json.dumps([min(seed_effective), max(seed_effective)]),
                        "mean_seed_ari": float(np.mean(aris)),
                        "min_seed_ari": float(np.min(aris)),
                        "mean_loglik": float(np.mean(scores)),
                        "seed0_weights": json.dumps([float(value) for value in weights]),
                    }
                )
    return pd.DataFrame(rows)


def select_model(refined: pd.DataFrame) -> pd.Series:
    candidates = refined[
        (refined["representation"] == "multiview_relative")
        & (refined["k"] > 1)
        & (refined["min_component_size_refit"] >= 5)
    ].copy()
    supported = candidates[
        (candidates["delta_bic_vs_k1"] > 0)
        & (candidates["delta_cv_per_dim_vs_k1"] > 0)
        & (candidates["mean_leave_project_delta_vs_k1_per_dim"] > 0)
    ]
    pool = supported if len(supported) else candidates
    return pool.sort_values("selection_score", ascending=False).iloc[0]


def profile_selected(
    selected: pd.Series,
    hard: pd.DataFrame,
    blocks: dict[str, list[str]],
    representations: dict[str, list[str]],
    full_matrices: dict,
) -> tuple[pd.DataFrame, dict, np.ndarray, np.ndarray]:
    representation = str(selected["representation"])
    pca_dim = int(selected["pca_dim"])
    covariance = str(selected["covariance"])
    k = int(selected["k"])
    x, variance = full_matrices[(representation, pca_dim)]
    model = fit_gmm(x, k, covariance, SEED, n_init=25)
    probabilities = model.predict_proba(x)
    labels = probabilities.argmax(axis=1)
    entropy = responsibility_entropy(probabilities)
    assignments = hard[
        [
            "instance_id",
            "source_database",
            "group_id",
            "nl_id",
            "fl_id",
            "fl_name",
            "fl_kind",
            "category",
            "fl_group_size",
            "nl_text",
            "fl_statement",
        ]
    ].copy()
    assignments["component"] = labels
    assignments["posterior_max"] = probabilities.max(axis=1)
    assignments["posterior_entropy"] = entropy
    for component in range(k):
        assignments[f"p_component_{component}"] = probabilities[:, component]

    profile_columns = [
        column for column in representations[representation] if column in hard and hard[column].nunique() > 1
    ]
    z = StandardScaler().fit_transform(hard[profile_columns].astype(float))
    profiles = []
    medoids = []
    for component in range(k):
        idx = np.where(labels == component)[0]
        mean_z = z[idx].mean(axis=0)
        strongest = sorted(zip(profile_columns, mean_z, strict=True), key=lambda item: abs(item[1]), reverse=True)[:12]
        center = model.means_[component]
        medoid = int(idx[np.argmin(np.linalg.norm(x[idx] - center, axis=1))])
        medoids.append(medoid)
        row = hard.iloc[medoid]
        profiles.append(
            {
                "component": component,
                "weight": float(model.weights_[component]),
                "n_hard_assignments": int(len(idx)),
                "mean_max_posterior": float(probabilities[idx].max(axis=1).mean()),
                "ambiguous_fraction_below_060": float((probabilities[idx].max(axis=1) < 0.6).mean()),
                "projects": {key: int(value) for key, value in hard.iloc[idx]["source_database"].value_counts().items()},
                "topologies": {key: int(value) for key, value in hard.iloc[idx]["category"].value_counts().items()},
                "declaration_kinds": {key: int(value) for key, value in hard.iloc[idx]["fl_kind"].value_counts().items()},
                "strongest_features": [
                    {"feature": feature, "mean_z": float(value)} for feature, value in strongest
                ],
                "medoid": {
                    "instance_id": row["instance_id"],
                    "database": row["source_database"],
                    "topology": row["category"],
                    "nl": base.compact(row["nl_text"], 700),
                    "fl": base.compact(row["fl_statement"], 700),
                },
            }
        )

    group_components = assignments.groupby("group_id")["component"].agg(list)
    mixed = group_components[group_components.map(lambda values: len(set(values)) > 1)]
    summary = {
        "configuration": {
            "representation": representation,
            "pca_dim": pca_dim,
            "explained_variance": variance,
            "covariance": covariance,
            "k": k,
            "reg_covar": REG_COVAR,
        },
        "weights": [float(value) for value in model.weights_],
        "component_sizes": component_sizes(labels, k),
        "mean_max_posterior": float(probabilities.max(axis=1).mean()),
        "median_max_posterior": float(np.median(probabilities.max(axis=1))),
        "decisive_fraction_080": float((probabilities.max(axis=1) >= 0.8).mean()),
        "ambiguous_fraction_060": float((probabilities.max(axis=1) < 0.6).mean()),
        "mixed_groups": int(len(mixed)),
        "total_groups": int(len(group_components)),
        "mixed_group_fraction": float(len(mixed) / len(group_components)),
        "profiles": profiles,
    }
    return assignments, summary, x, probabilities


def save_plots(
    selected: pd.Series,
    grid: pd.DataFrame,
    hard: pd.DataFrame,
    assignments: pd.DataFrame,
    x: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    representation = str(selected["representation"])
    pca_dim = int(selected["pca_dim"])
    covariance = str(selected["covariance"])
    subset = grid[
        (grid["representation"] == representation)
        & (grid["pca_dim"] == pca_dim)
        & (grid["covariance"] == covariance)
    ].sort_values("k")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes[0, 0].plot(subset["k"], subset["delta_bic_vs_k1"], marker="o", label="BIC")
    axes[0, 0].plot(subset["k"], subset["delta_icl_vs_k1"], marker="o", label="ICL")
    axes[0, 0].axhline(0, color="gray", linestyle="--")
    axes[0, 0].set_title("Evidence relative to one Gaussian\npositive favors mixture")
    axes[0, 0].set_xlabel("components")
    axes[0, 0].set_ylabel("criterion improvement")
    axes[0, 0].legend()

    axes[0, 1].errorbar(
        subset["k"],
        subset["delta_cv_per_dim_vs_k1"],
        yerr=subset["cv_loglik_per_dim_std"] / math.sqrt(5),
        marker="o",
        capsize=3,
    )
    axes[0, 1].axhline(0, color="gray", linestyle="--")
    axes[0, 1].set_title("Five-fold NL-group-held-out likelihood")
    axes[0, 1].set_xlabel("components")
    axes[0, 1].set_ylabel("per-dimension improvement vs k=1")

    axes[1, 0].hist(assignments["posterior_max"], bins=np.linspace(0.5, 1.0, 21), color="#4477aa", edgecolor="white")
    axes[1, 0].axvline(0.8, color="black", linestyle="--", label="decisive threshold")
    axes[1, 0].set_xlabel("maximum posterior responsibility")
    axes[1, 0].set_ylabel("pairs")
    axes[1, 0].set_title("Assignment certainty")
    axes[1, 0].legend()

    pca2 = PCA(n_components=2, random_state=SEED).fit_transform(x)
    scatter = axes[1, 1].scatter(
        pca2[:, 0],
        pca2[:, 1],
        c=assignments["component"],
        s=20 + 35 * assignments["posterior_max"],
        alpha=0.75,
        cmap="tab10",
        edgecolor="black",
        linewidth=0.2,
    )
    axes[1, 1].set_title("Selected GMM\nsize = posterior confidence")
    axes[1, 1].set_xlabel("latent PC 1")
    axes[1, 1].set_ylabel("latent PC 2")
    fig.colorbar(scatter, ax=axes[1, 1], label="component")
    fig.tight_layout()
    fig.savefig(HERE / "gmm_summary.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for component, group in assignments.assign(pc1=pca2[:, 0], pc2=pca2[:, 1]).groupby("component"):
        axes[0].scatter(group["pc1"], group["pc2"], label=f"component {component}", alpha=0.75, s=30)
    axes[0].set_title("GMM components")
    axes[0].legend()
    for project, group in assignments.assign(pc1=pca2[:, 0], pc2=pca2[:, 1]).groupby("source_database"):
        axes[1].scatter(group["pc1"], group["pc2"], label=project, alpha=0.75, s=30)
    axes[1].set_title("Same latent space, colored by project")
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.set_xlabel("latent PC 1")
        axis.set_ylabel("latent PC 2")
    fig.tight_layout()
    fig.savefig(HERE / "gmm_embedding.png", dpi=180)
    plt.close(fig)


def write_report(
    selected: pd.Series,
    summary: dict,
    refined: pd.DataFrame,
    bayesian: pd.DataFrame,
) -> None:
    configuration = summary["configuration"]
    selected_columns = [
        "representation",
        "pca_dim",
        "covariance",
        "k",
        "delta_bic_vs_k1",
        "delta_icl_vs_k1",
        "delta_cv_per_dim_vs_k1",
        "mean_leave_project_delta_vs_k1_per_dim",
        "seed_ari",
        "subsample_ari",
        "project_nmi",
        "mean_max_probability_refit",
        "selection_score",
    ]
    top = refined.sort_values("selection_score", ascending=False).head(12)
    bayes_summary = (
        bayesian.groupby(["pca_dim", "covariance"])
        .agg(
            mean_effective=("mean_effective_components_002", "mean"),
            min_effective=("mean_effective_components_002", "min"),
            max_effective=("mean_effective_components_002", "max"),
            mean_seed_ari=("mean_seed_ari", "mean"),
        )
        .reset_index()
    )
    supported = (
        selected["delta_bic_vs_k1"] > 0
        and selected["delta_cv_per_dim_vs_k1"] > 0
        and selected["mean_leave_project_delta_vs_k1_per_dim"] > 0
    )
    lines = [
        "# Label-free Gaussian-mixture results",
        "",
        "No triplet, pairwise, or outcome labels were read by this experiment.",
        "",
        "## Selected model",
        "",
        f"- representation: `{configuration['representation']}`",
        f"- PCA dimension: {configuration['pca_dim']} ({configuration['explained_variance']:.1%} variance retained)",
        f"- covariance: `{configuration['covariance']}`",
        f"- components: {configuration['k']}",
        f"- BIC improvement over one Gaussian: {selected['delta_bic_vs_k1']:.2f}",
        f"- ICL improvement over one Gaussian: {selected['delta_icl_vs_k1']:.2f}",
        f"- group-held-out log-likelihood improvement per dimension: {selected['delta_cv_per_dim_vs_k1']:.4f}",
        f"- leave-project-out improvement per dimension: {selected['mean_leave_project_delta_vs_k1_per_dim']:.4f}",
        f"- seed ARI: {selected['seed_ari']:.3f}",
        f"- 80% NL-group-subsample ARI: {selected['subsample_ari']:.3f}",
        f"- project NMI: {selected['project_nmi']:.4f}",
        f"- all three one-Gaussian comparisons support a mixture: **{supported}**",
        "",
        "## What emerged",
        "",
        f"- component weights: {[round(value, 3) for value in summary['weights']]}",
        f"- hard-assignment sizes: {summary['component_sizes']}",
        f"- mean maximum posterior: {summary['mean_max_posterior']:.3f}",
        f"- decisive assignments (posterior >= 0.8): {summary['decisive_fraction_080']:.1%}",
        f"- ambiguous assignments (posterior < 0.6): {summary['ambiguous_fraction_060']:.1%}",
        f"- groups containing multiple components: {summary['mixed_groups']} / {summary['total_groups']} ({summary['mixed_group_fraction']:.1%})",
        "",
    ]
    for profile in summary["profiles"]:
        lines.extend(
            [
                f"### Component {profile['component']}",
                "",
                f"- weight={profile['weight']:.3f}, hard n={profile['n_hard_assignments']}, mean max posterior={profile['mean_max_posterior']:.3f}",
                f"- declaration kinds: {profile['declaration_kinds']}",
                f"- topologies: {profile['topologies']}",
                f"- strongest features: {profile['strongest_features'][:6]}",
                f"- medoid NL: {profile['medoid']['nl']}",
                f"- medoid FL: `{profile['medoid']['fl']}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Strongest finite-GMM candidates",
            "",
            markdown_table(top, selected_columns),
            "",
            "## Bayesian-GMM component counts",
            "",
            markdown_table(bayes_summary),
            "",
            "## Interpretation rule",
            "",
            "A component is not yet a semantic case. The defensible claim is limited to whether a reproducible, project-generalizing density mixture exists in the engineered representation. Component meanings must be checked against source examples or later behavioral labels.",
        ]
    )
    (HERE / "gmm_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    data, blocks = base.load_feature_table()
    hard = data[data["fl_group_size"] > 1].reset_index(drop=True)
    representations = base.representation_columns(blocks)
    full_matrices, fold_matrices = build_matrices(hard, blocks, representations)
    grid = run_grid(hard, full_matrices, fold_matrices)
    grid.to_csv(HERE / "gmm_grid.csv", index=False)

    indices = candidate_indices(grid)
    refined = resampling_diagnostics(
        grid, indices, hard, full_matrices, fold_matrices, blocks, representations
    )
    refined.to_csv(HERE / "gmm_refined_candidates.csv", index=False)

    bayesian = run_bayesian_gmm(hard, full_matrices)
    bayesian.to_csv(HERE / "bayesian_gmm.csv", index=False)

    selected = select_model(refined)
    assignments, summary, x, probabilities = profile_selected(
        selected, hard, blocks, representations, full_matrices
    )
    assignments.to_csv(HERE / "gmm_assignments.csv", index=False)
    (HERE / "selected_gmm.json").write_text(
        json.dumps({"selection": selected.to_dict(), "summary": summary}, indent=2, default=str),
        encoding="utf-8",
    )
    save_plots(selected, grid, hard, assignments, x, probabilities)
    write_report(selected, summary, refined, bayesian)
    print(
        json.dumps(
            {
                "selected": selected.to_dict(),
                "summary": {key: value for key, value in summary.items() if key != "profiles"},
                "outputs": sorted(path.name for path in HERE.iterdir() if path.is_file()),
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
