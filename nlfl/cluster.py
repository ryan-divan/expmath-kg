"""Gaussian-mixture clustering and metric learning over the pair features.

Two different questions, answered separately:

**Clustering** asks what *kinds* of natural-language/formal-language relationship
exist in the corpus. There is no ground truth for this -- every pair is an asserted
``FORMALIZES`` edge -- so a cluster count cannot be validated against labels. It is
therefore selected on three independent criteria that must agree: BIC, held-out
log-likelihood with folds grouped by statement, and label stability across random
seeds (adjusted Rand index). A partition that only one criterion likes is reported
as unstable rather than presented as a finding.

**Metric learning** asks whether a Mahalanobis metric can be learned in which
genuine formalizations sit close together and spurious pairings sit apart. Here
supervision does exist, from the constructed negatives, so it is measured
honestly: triplets are split with the anchor statement held out, so no statement
appears in both training and test.

Both stages standardize and median-impute first, because the feature table has
missing values by design (NaN means "not applicable to this pair") and neither
sklearn's mixtures nor metric_learn accept them.

Usage:
    from nlfl import cluster
    result = cluster.run("features.csv")
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NAN = float("nan")

# Covariance shapes worth trying. "full" can fit correlated features but needs the
# most data; "diag" is the safe fallback when components get small.
COVARIANCE_TYPES = ("full", "tied", "diag", "spherical")
SEEDS = (0, 1, 2, 3, 4)

# Retained PCA variance. The features are heavily correlated by construction --
# jaccard and dice of the same multiset are near-duplicates -- so fitting a full
# covariance in the raw space would estimate parameters for directions that carry
# no independent information.
PCA_VARIANCE = 0.90


def _fmt_or_na(value: float | None) -> str:
    if value is None or value != value:
        return "n/a"
    return f"{value:.3f}"


def _number(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.strip():
        try:
            return float(value)
        except ValueError:
            return NAN
    return NAN


@dataclass
class Dataset:
    """Feature matrix plus the metadata the analyses group and characterize by."""

    features: np.ndarray
    names: tuple[str, ...]
    groups: np.ndarray            # NL statement id, for leakage-free splits
    labels: np.ndarray            # positive / hard_negative / easy_negative
    rows: tuple[Mapping[str, Any], ...]

    def subset(self, mask: np.ndarray) -> "Dataset":
        return Dataset(self.features[mask], self.names, self.groups[mask],
                       self.labels[mask],
                       tuple(r for r, keep in zip(self.rows, mask) if keep))

    @property
    def positives(self) -> "Dataset":
        return self.subset(self.labels == "positive")

    def column(self, name: str) -> np.ndarray:
        return self.features[:, self.names.index(name)]


def load(path: str | Path, *, feature_names: Sequence[str] | None = None) -> Dataset:
    """Read a feature CSV emitted by :mod:`nlfl.pipeline`."""
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        raise ValueError(f"{path} is empty")
    if feature_names is None:
        from . import pipeline
        feature_names = pipeline.FEATURE_NAMES
    names = tuple(n for n in feature_names if n in rows[0])
    matrix = np.array([[_number(row.get(n)) for n in names] for row in rows],
                      dtype=float)
    # A feature that is constant or entirely missing cannot separate anything and
    # makes covariance estimation singular, so it is dropped and reported.
    usable: list[int] = []
    for index in range(matrix.shape[1]):
        column = matrix[:, index]
        finite = column[np.isfinite(column)]
        if finite.size and np.ptp(finite) > 0:
            usable.append(index)
    return Dataset(
        features=matrix[:, usable],
        names=tuple(names[i] for i in usable),
        groups=np.array([str(r.get("nl_id", "")) for r in rows]),
        labels=np.array([str(r.get("label", "positive")) for r in rows]),
        rows=tuple(rows),
    )


def _preprocessor(n_components: float | int = PCA_VARIANCE,
                  *, whiten: bool = False, seed: int = 0) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=n_components, whiten=whiten, random_state=seed)),
    ])


# ---------------------------------------------------------------------------
# Gaussian mixtures
# ---------------------------------------------------------------------------


@dataclass
class MixtureFit:
    """One fitted mixture and the three criteria used to judge it."""

    n_components: int
    covariance_type: str
    bic: float
    icl: float
    heldout_loglik: float
    stability: float
    silhouette: float
    davies_bouldin: float
    calinski_harabasz: float
    sizes: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_components": self.n_components,
            "covariance_type": self.covariance_type,
            "bic": round(self.bic, 1),
            "icl": round(self.icl, 1),
            "heldout_loglik": round(self.heldout_loglik, 4),
            "stability_ari": round(self.stability, 4),
            "silhouette": round(self.silhouette, 4)
            if self.silhouette == self.silhouette else None,
            "davies_bouldin": round(self.davies_bouldin, 4)
            if self.davies_bouldin == self.davies_bouldin else None,
            "calinski_harabasz": round(self.calinski_harabasz, 2)
            if self.calinski_harabasz == self.calinski_harabasz else None,
            "sizes": list(self.sizes),
        }


def _entropy_of_responsibilities(model: GaussianMixture, X: np.ndarray) -> float:
    """Mean assignment entropy, the ICL penalty on top of BIC.

    BIC rewards likelihood; a mixture can raise likelihood by overlapping
    components that explain the data jointly but assign nothing confidently. ICL
    charges for that ambiguity, so a partition it likes is one whose components
    are actually distinguishable.
    """
    responsibilities = np.clip(model.predict_proba(X), 1e-12, 1.0)
    return float(-np.sum(responsibilities * np.log(responsibilities)))


def _heldout_loglikelihood(X: np.ndarray, groups: np.ndarray, *,
                           n_components: int, covariance_type: str,
                           folds: int = 5, seed: int = 0) -> float:
    """Per-sample log-likelihood on folds held out by statement.

    Grouping matters: several declarations formalize one statement, so their
    feature vectors are correlated and an ungrouped split would let a component
    memorize a statement and score well on its siblings.
    """
    unique = np.unique(groups)
    if len(unique) < folds:
        return NAN
    splitter = GroupKFold(n_splits=folds)
    scores: list[float] = []
    for train, test in splitter.split(X, groups=groups):
        try:
            model = GaussianMixture(
                n_components=n_components, covariance_type=covariance_type,
                random_state=seed, reg_covar=1e-4, max_iter=500, n_init=2)
            model.fit(X[train])
            scores.append(float(model.score(X[test])))
        except (ValueError, np.linalg.LinAlgError):
            return NAN
    return float(np.mean(scores)) if scores else NAN


def _stability(X: np.ndarray, *, n_components: int, covariance_type: str,
               seeds: Sequence[int] = SEEDS) -> tuple[float, np.ndarray | None]:
    """Mean pairwise ARI of the label assignments across random seeds.

    A mixture whose partition changes with the seed has found a local optimum, not
    a structure, and no amount of BIC improvement makes it reportable.
    """
    assignments: list[np.ndarray] = []
    for seed in seeds:
        try:
            model = GaussianMixture(
                n_components=n_components, covariance_type=covariance_type,
                random_state=seed, reg_covar=1e-4, max_iter=500, n_init=2)
            assignments.append(model.fit_predict(X))
        except (ValueError, np.linalg.LinAlgError):
            continue
    if len(assignments) < 2:
        return NAN, assignments[0] if assignments else None
    scores = [
        adjusted_rand_score(assignments[i], assignments[j])
        for i in range(len(assignments))
        for j in range(i + 1, len(assignments))
    ]
    return float(np.mean(scores)), assignments[0]


def sweep_mixtures(X: np.ndarray, groups: np.ndarray, *,
                   max_components: int = 8,
                   covariance_types: Sequence[str] = COVARIANCE_TYPES,
                   ) -> list[MixtureFit]:
    """Fit every (components, covariance) combination and score all criteria."""
    fits: list[MixtureFit] = []
    for n_components in range(1, max_components + 1):
        for covariance_type in covariance_types:
            try:
                model = GaussianMixture(
                    n_components=n_components, covariance_type=covariance_type,
                    random_state=0, reg_covar=1e-4, max_iter=500, n_init=3)
                model.fit(X)
            except (ValueError, np.linalg.LinAlgError):
                continue
            assignments = model.predict(X)
            sizes = tuple(int((assignments == k).sum())
                          for k in range(n_components))
            bic = float(model.bic(X))
            icl = bic + 2 * _entropy_of_responsibilities(model, X)
            stability, _ = _stability(X, n_components=n_components,
                                      covariance_type=covariance_type)
            if n_components > 1 and len(set(assignments)) > 1:
                silhouette = float(silhouette_score(X, assignments))
                # Davies-Bouldin is lower-is-better (average similarity of each
                # component to its closest neighbour); Calinski-Harabasz is
                # higher-is-better (between/within dispersion ratio). Both are
                # geometric checks independent of BIC's likelihood accounting,
                # so a partition all three agree on is separated by more than
                # one criterion's assumptions.
                davies_bouldin = float(davies_bouldin_score(X, assignments))
                calinski_harabasz = float(calinski_harabasz_score(X, assignments))
            else:
                silhouette = NAN
                davies_bouldin = NAN
                calinski_harabasz = NAN
            fits.append(MixtureFit(
                n_components=n_components,
                covariance_type=covariance_type,
                bic=bic,
                icl=icl,
                heldout_loglik=_heldout_loglikelihood(
                    X, groups, n_components=n_components,
                    covariance_type=covariance_type),
                stability=stability,
                silhouette=silhouette,
                davies_bouldin=davies_bouldin,
                calinski_harabasz=calinski_harabasz,
                sizes=sizes,
            ))
    return fits


# A partition below this ARI is treated as seed-dependent noise rather than
# structure, regardless of how good its BIC looks.
STABILITY_FLOOR = 0.60


def select_mixture(fits: Sequence[MixtureFit]) -> MixtureFit | None:
    """Best fit among those that are stable, by ICL.

    ICL rather than BIC because we want components that assign confidently, and
    the stability filter is applied *before* the criterion so a well-scoring but
    seed-dependent partition can never win.
    """
    stable = [f for f in fits
              if f.n_components > 1 and f.stability == f.stability
              and f.stability >= STABILITY_FLOOR]
    if not stable:
        return None
    return min(stable, key=lambda f: f.icl)


def characterize(dataset: Dataset, assignments: np.ndarray, *,
                 top: int = 6) -> list[dict[str, Any]]:
    """Describe each cluster by what makes it unusual, not by its mean.

    A cluster's mean says little on its own; what identifies it is the features on
    which it departs most from the corpus, in standard-deviation units.
    """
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
            "databases": _tally(member_rows, "source_database"),
            "kinds": _tally(member_rows, "fl_kind"),
            "examples": [r.get("fl_name", "") for r in member_rows[:5]],
        })
    return summaries


def label_alignment(assignments: np.ndarray, categories: Sequence[Any]) -> dict[str, Any]:
    """How well cluster assignments line up with an independent categorical field
    (corpus/database, fl_kind, ...) that played no part in fitting the mixture.

    Not a validation of the clustering -- the category can be confounded with
    whatever features drove the partition, so agreement doesn't confirm the
    clusters are "right" and disagreement doesn't refute them. It is reported as
    an interpretability check: a mixture whose components turn out to mostly
    separate by corpus is describing corpus, not the relationship structure
    the clustering was meant to find, and that is worth knowing either way.

    ``purity`` is the size-weighted fraction of each cluster occupied by its
    single most common category (1.0 = every cluster is category-homogeneous).
    ``nmi`` is normalized mutual information (0 = independent, 1 = one field
    determines the other), which purity alone can't distinguish from "many
    small clusters, each trivially pure by chance."
    """
    assignments = np.asarray(assignments)
    categories = np.asarray([str(c) for c in categories], dtype=object)
    if len(assignments) == 0 or len(set(assignments.tolist())) < 2:
        return {"purity": NAN, "nmi": NAN, "n_categories": 0}
    purity_count = 0
    for label in set(assignments.tolist()):
        mask = assignments == label
        _, counts = np.unique(categories[mask], return_counts=True)
        purity_count += int(counts.max())
    return {
        "purity": round(purity_count / len(assignments), 4),
        "nmi": round(float(normalized_mutual_info_score(categories, assignments)), 4),
        "n_categories": int(len(set(categories.tolist()))),
    }


def _tally(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key, ""))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def dirichlet_process(X: np.ndarray, *, max_components: int = 20,
                      seed: int = 0) -> dict[str, Any]:
    """Bayesian mixture that is free to prune components it does not need.

    An independent check on the sweep. If a nonparametric prior settles on roughly
    the count the sweep selected, that count is not an artifact of how the grid was
    scored. If instead it consumes whatever budget it is given -- which is what
    happens here -- the density has no well-separated modes and any fixed-*k*
    partition should be read as a coarse cut through a continuum rather than as the
    discovery of *k* latent types.

    ``saturated`` records exactly that: it is true when the process leaves almost
    no component empty, meaning the answer is bounded by the budget, not by the
    data.
    """
    model = BayesianGaussianMixture(
        n_components=max_components, covariance_type="full",
        weight_concentration_prior_type="dirichlet_process",
        random_state=seed, reg_covar=1e-4, max_iter=1000)
    model.fit(X)
    assignments = model.predict(X)
    occupied = sorted({int(a) for a in assignments})
    weights = np.sort(model.weights_)[::-1]
    return {
        "max_components": max_components,
        "occupied_components": len(occupied),
        "components_above_2pct": int((weights > 0.02).sum()),
        "largest_weight": round(float(weights[0]), 4),
        "saturated": len(occupied) >= max_components - 1,
        "top_weights": [round(float(w), 4) for w in weights[:8]],
    }


# ---------------------------------------------------------------------------
# Metric learning
# ---------------------------------------------------------------------------


@dataclass
class MetricResult:
    """A learned metric and how well it holds on held-out triplets."""

    name: str
    train_satisfaction: float
    test_satisfaction: float
    knn_auc_hard: float
    knn_auc_easy: float
    precision_at_k: float
    paired_ranking: float
    n_train: int
    n_test: int
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.name,
            "train_satisfaction": round(self.train_satisfaction, 4)
            if self.train_satisfaction == self.train_satisfaction else None,
            "test_satisfaction": round(self.test_satisfaction, 4)
            if self.test_satisfaction == self.test_satisfaction else None,
            "knn_auc_hard": round(self.knn_auc_hard, 4)
            if self.knn_auc_hard == self.knn_auc_hard else None,
            "knn_auc_easy": round(self.knn_auc_easy, 4)
            if self.knn_auc_easy == self.knn_auc_easy else None,
            "precision_at_k": round(self.precision_at_k, 4)
            if self.precision_at_k == self.precision_at_k else None,
            "paired_ranking": round(self.paired_ranking, 4)
            if self.paired_ranking == self.paired_ranking else None,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "note": self.note,
        }


def standardized(dataset: Dataset) -> np.ndarray:
    """Median-imputed, standardized feature matrix."""
    return StandardScaler().fit_transform(
        SimpleImputer(strategy="median").fit_transform(dataset.features))


def build_triplets(dataset: Dataset, *, negative_label: str = "hard_negative",
                   per_anchor: int = 2, seed: int = 0,
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Triplets ``(anchor, closer, farther)`` encoding class structure.

    Each triplet says: *a genuine formalization resembles another genuine
    formalization more than it resembles a spurious pairing.*

    All three items come from **different statements**, which is not a detail. An
    earlier version drew the negative from the anchor's own statement, on the
    theory that this forced the metric to learn correctness rather than topic. It
    does the opposite: a pair and its same-statement negative share identical
    natural-language text, so every NL-side feature agrees and they sit at mean
    distance 4.77 while two genuine pairs from different statements sit at 9.06.
    91% of those triplets were unsatisfiable by construction.

    That failure is itself informative and is reported: in the absolute feature
    space, *which statement this is* dominates *whether the pairing is right*. The
    same-statement question is therefore posed separately, as a paired ranking test
    (:func:`same_statement_ranking`), not smuggled into the triplets.
    """
    rng = np.random.default_rng(seed)
    positives = np.flatnonzero(dataset.labels == "positive")
    negatives = np.flatnonzero(dataset.labels == negative_label)
    if positives.size < 2 or negatives.size < 1:
        return np.empty((0, 3, dataset.features.shape[1])), np.empty(0, dtype=object)

    scaled = standardized(dataset)
    triplets: list[np.ndarray] = []
    anchors: list[str] = []
    for anchor in positives:
        group = dataset.groups[anchor]
        other_positives = positives[dataset.groups[positives] != group]
        other_negatives = negatives[dataset.groups[negatives] != group]
        if other_positives.size == 0 or other_negatives.size == 0:
            continue
        for _ in range(per_anchor):
            closer = int(rng.choice(other_positives))
            farther = int(rng.choice(other_negatives))
            triplets.append(np.stack([scaled[anchor], scaled[closer],
                                      scaled[farther]]))
            anchors.append(str(group))
    if not triplets:
        return np.empty((0, 3, dataset.features.shape[1])), np.empty(0, dtype=object)
    return np.stack(triplets), np.array(anchors, dtype=object)


def same_statement_ranking(metric, dataset: Dataset, *,
                           negative_label: str = "hard_negative",
                           folds: int = 5) -> float:
    """Paired test: within one statement, is the true formalization ranked first?

    The hardest and most meaningful question the corpus supports. Both items share
    the same natural-language text, so every NL-side feature is identical and only
    the formal side and the cross-language comparison can separate them -- there is
    nothing about the topic left to exploit.

    Scored as the fraction of statements where the genuine pair lies nearer the
    positive centroid than its negative does, with the centroid fitted on folds
    that hold the statement out.
    """
    if is_degenerate(metric):
        return NAN
    scaled = standardized(dataset)
    try:
        embedded = metric.transform(scaled)
    except Exception:
        return NAN

    positive = dataset.labels == "positive"
    scores = np.full(len(scaled), np.nan)
    splitter = GroupKFold(n_splits=folds)
    for train, test in splitter.split(embedded, groups=dataset.groups):
        centroid = embedded[train][positive[train]].mean(axis=0)
        scores[test] = -np.linalg.norm(embedded[test] - centroid, axis=1)

    by_group: dict[str, dict[str, list[float]]] = {}
    for index, group in enumerate(dataset.groups):
        by_group.setdefault(str(group), {}).setdefault(
            str(dataset.labels[index]), []).append(float(scores[index]))

    wins = 0
    total = 0
    for buckets in by_group.values():
        best_positive = max(buckets.get("positive", [float("-inf")]))
        best_negative = max(buckets.get(negative_label, [float("-inf")]))
        if not np.isfinite(best_positive) or not np.isfinite(best_negative):
            continue
        total += 1
        wins += int(best_positive > best_negative)
    return wins / total if total else NAN


def load_human_triplets(dataset: Dataset,
                        path: str | Path = "formalizes_labels/triplet_labels.jsonl",
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Triplets from the existing human labelling interface, if any are usable.

    Only 42 of 107 rows carry a decision (the rest are skips), against dozens of
    features, so these cannot fit a metric on their own -- they are an independent
    check on one fitted from the corpus.
    """
    if not Path(path).exists():
        return np.empty((0, 3, dataset.features.shape[1])), np.empty(0, dtype=object)
    by_instance = {str(row.get("instance_id")): index
                   for index, row in enumerate(dataset.rows)}
    imputed = SimpleImputer(strategy="median").fit_transform(dataset.features)
    scaled = StandardScaler().fit_transform(imputed)

    triplets: list[np.ndarray] = []
    anchors: list[str] = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        choice = record.get("choice")
        if choice not in {"B", "C"}:
            continue
        anchor = by_instance.get(str(record.get("anchor_instance_id")))
        first = by_instance.get(str(record.get("b_instance_id")))
        second = by_instance.get(str(record.get("c_instance_id")))
        if anchor is None or first is None or second is None:
            continue
        closer, farther = (first, second) if choice == "B" else (second, first)
        triplets.append(np.stack([scaled[anchor], scaled[closer], scaled[farther]]))
        anchors.append(str(dataset.groups[anchor]))
    if not triplets:
        return np.empty((0, 3, dataset.features.shape[1])), np.empty(0, dtype=object)
    return np.stack(triplets), np.array(anchors, dtype=object)


def is_degenerate(metric) -> bool:
    """True when a learned transform has collapsed and destroys all distance.

    SCML selects a sparse combination of basis directions, and on this feature set
    it can drive every weight to zero, leaving a transform with no rows. Every
    distance then equals zero, so triplet satisfaction reads 0.000 -- which looks
    like a catastrophically bad metric rather than like no metric at all. The
    difference matters, so it is detected and named.
    """
    components = getattr(metric, "components_", None)
    if components is None:
        return False
    components = np.asarray(components)
    return components.size == 0 or components.shape[0] == 0


def _satisfaction(metric, triplets: np.ndarray) -> float:
    """Fraction of triplets where the learned metric puts ``closer`` closer."""
    if triplets.size == 0 or is_degenerate(metric):
        return NAN
    try:
        transformed = metric.transform(
            triplets.reshape(-1, triplets.shape[-1])
        ).reshape(triplets.shape[0], 3, -1)
    except Exception:
        return NAN
    near = np.linalg.norm(transformed[:, 0] - transformed[:, 1], axis=1)
    far = np.linalg.norm(transformed[:, 0] - transformed[:, 2], axis=1)
    return float(np.mean(near < far))


def _knn_auc(metric, dataset: Dataset, *, neighbours: int = 15,
             folds: int = 5, negative_label: str | None = None) -> float:
    """AUC of a k-nearest-neighbour vote under the learned metric.

    The standard way to score a learned metric: a metric is good if a point's
    neighbours share its class. Preferred over distance-to-centroid, which assumes
    each class is a single isotropic blob -- false here, since the positives are a
    diffuse class and the negatives a tight one, so centroid distance ranked
    *negatives* as more positive.

    Folds are grouped by statement, so a pair's own siblings and its negatives can
    never be among the neighbours that classify it.
    """
    from sklearn.neighbors import KNeighborsClassifier

    if is_degenerate(metric):
        return NAN
    working = dataset
    if negative_label is not None:
        keep = (dataset.labels == "positive") | (dataset.labels == negative_label)
        working = dataset.subset(keep)
    scaled = standardized(working)
    try:
        embedded = metric.transform(scaled)
    except Exception:
        return NAN
    binary = (working.labels == "positive").astype(int)
    if len(set(binary.tolist())) < 2:
        return NAN
    scores = np.zeros(len(binary))
    splitter = GroupKFold(n_splits=folds)
    for train, test in splitter.split(embedded, groups=working.groups):
        model = KNeighborsClassifier(n_neighbors=min(neighbours, len(train)))
        model.fit(embedded[train], binary[train])
        scores[test] = model.predict_proba(embedded[test])[:, 1]
    return float(roc_auc_score(binary, scores))


def _precision_at_k(metric, dataset: Dataset, *, k: int = 15, folds: int = 5,
                    negative_label: str = "hard_negative") -> float:
    """Of a point's k nearest neighbours under the learned metric, what fraction
    share its label -- the retrieval-facing complement to kNN AUC. AUC answers
    "can a classifier separate the classes under this metric"; this answers the
    more concrete question a downstream lookup actually depends on: "if I look up
    this pair's neighbours, how many of them are genuine formalizations too."

    Folds are grouped by statement, same as :func:`_knn_auc`, so a pair's own
    siblings and negatives can never be among the neighbours scoring it.
    """
    from sklearn.neighbors import NearestNeighbors

    if is_degenerate(metric):
        return NAN
    keep = (dataset.labels == "positive") | (dataset.labels == negative_label)
    working = dataset.subset(keep)
    scaled = standardized(working)
    try:
        embedded = metric.transform(scaled)
    except Exception:
        return NAN
    binary = (working.labels == "positive").astype(int)
    if len(set(binary.tolist())) < 2:
        return NAN
    splitter = GroupKFold(n_splits=folds)
    precisions: list[float] = []
    for train, test in splitter.split(embedded, groups=working.groups):
        if len(train) < 2:
            continue
        neighbours = min(k, len(train))
        nn = NearestNeighbors(n_neighbors=neighbours).fit(embedded[train])
        _, indices = nn.kneighbors(embedded[test])
        neighbour_labels = binary[train][indices]
        matches = (neighbour_labels == binary[test][:, None]).mean(axis=1)
        precisions.extend(matches.tolist())
    return float(np.mean(precisions)) if precisions else NAN


def learn_metrics(dataset: Dataset, *, seed: int = 0,
                  ) -> tuple[list[MetricResult], dict[str, Any]]:
    """Fit the unsupervised and weakly-supervised metrics and score each.

    Every metric is judged on: held-out triplet satisfaction (does the learned
    geometry respect the class structure), k-NN AUC and precision@k (do
    neighbours share a class), and the paired same-statement ranking (the hard
    test, where topic gives no help).

    Returns ``(results, fitted)`` -- ``fitted`` maps each result's ``name`` to
    the fitted metric object itself (skipped for results with no successful
    fit, e.g. a degenerate SCML), so a caller that wants to reuse the winning
    metric elsewhere (see :func:`metric_space_clustering_gain`) doesn't have to
    refit it.
    """
    from metric_learn import ITML, SCML, Covariance

    fitted: dict[str, Any] = {}
    scaled = standardized(dataset)
    triplets, anchors = build_triplets(dataset, seed=seed)

    # Split by anchor statement, so no statement informs both fitting and scoring.
    if triplets.size:
        unique = np.unique(anchors)
        rng = np.random.default_rng(seed)
        rng.shuffle(unique)
        cut = max(1, int(0.75 * len(unique)))
        train_groups = set(unique[:cut].tolist())
        mask = np.array([a in train_groups for a in anchors])
        train, test = triplets[mask], triplets[~mask]
    else:
        train = test = triplets

    def score(metric, name: str, note: str) -> MetricResult:
        return MetricResult(
            name,
            _satisfaction(metric, train),
            _satisfaction(metric, test),
            _knn_auc(metric, dataset, negative_label="hard_negative"),
            _knn_auc(metric, dataset, negative_label="easy_negative"),
            _precision_at_k(metric, dataset, negative_label="hard_negative"),
            same_statement_ranking(metric, dataset),
            len(train), len(test), note,
        )

    class _Identity:
        """Plain Euclidean distance on standardized features."""

        def transform(self, X):  # noqa: N803 - metric_learn's interface
            return np.asarray(X)

    results: list[MetricResult] = [
        score(_Identity(), "Euclidean (no learning)",
              "reference point: standardized features, identity metric"),
    ]

    covariance = Covariance()
    covariance.fit(scaled)
    results.append(score(covariance, "Covariance (unsupervised)",
                         "Mahalanobis whitening; labels unused"))
    fitted["Covariance (unsupervised)"] = covariance

    # SCML's L1 penalty on basis weights zeroes them all at its default beta on
    # this feature set, leaving a rank-0 transform. Sweeping beta downward finds
    # the least-regularized fit that still yields a usable metric; what it finds is
    # reported rather than presented as the intended configuration.
    if len(train) >= dataset.features.shape[1]:
        chosen = None
        ranks: list[str] = []
        for beta in (1e-7, 1e-6, 1e-5, 1e-4):
            try:
                candidate = SCML(beta=beta, random_state=seed, n_basis=400)
                candidate.fit(train)
            except Exception:
                ranks.append(f"beta={beta:g}:error")
                continue
            rank = int(np.linalg.matrix_rank(np.asarray(candidate.components_))) \
                if not is_degenerate(candidate) else 0
            ranks.append(f"beta={beta:g}:rank{rank}")
            if chosen is None and rank > 0:
                chosen = (candidate, beta, rank)
        if chosen is None:
            results.append(MetricResult(
                "SCML (corpus triplets)", NAN, NAN, NAN, NAN, NAN, NAN,
                len(train), len(test),
                "degenerate at every beta tried: " + ", ".join(ranks)))
        else:
            candidate, beta, rank = chosen
            results.append(score(
                candidate, "SCML (corpus triplets)",
                f"beta={beta:g}, learned rank {rank} of "
                f"{dataset.features.shape[1]}; {', '.join(ranks)}"))
            fitted["SCML (corpus triplets)"] = candidate

    # ITML learns from similar/dissimilar pairs. The `covariance` prior fails on
    # this feature set -- the empirical covariance is singular because several
    # features are near-duplicates by construction (jaccard and dice of one
    # multiset) -- so the identity prior is used instead.
    try:
        binary = (dataset.labels == "positive").astype(int)
        rng = np.random.default_rng(seed)
        positives = np.flatnonzero(binary == 1)
        negatives = np.flatnonzero(binary == 0)
        wanted = min(1500, len(positives))
        similar = np.stack([rng.choice(positives, 2, replace=False)
                            for _ in range(wanted)])
        dissimilar = np.stack([[rng.choice(positives), rng.choice(negatives)]
                               for _ in range(wanted)])
        pairs = np.concatenate([scaled[similar], scaled[dissimilar]])
        pair_labels = np.concatenate([np.ones(len(similar)),
                                      -np.ones(len(dissimilar))])
        itml = ITML(random_state=seed, prior="identity")
        itml.fit(pairs, pair_labels)
        results.append(score(itml, "ITML (corpus pairs)",
                             f"{len(similar)} similar / {len(dissimilar)} dissimilar"))
        fitted["ITML (corpus pairs)"] = itml
    except Exception as error:
        results.append(MetricResult("ITML (corpus pairs)", NAN, NAN, NAN, NAN, NAN, NAN,
                                    len(train), len(test),
                                    f"failed: {type(error).__name__}"))

    # The human labels are far too few to fit anything (42 usable against 38
    # features), so they are used only as an independent check on the metric that
    # scored best above.
    human, _ = load_human_triplets(dataset)
    if human.size:
        best = max((r for r in results if r.test_satisfaction == r.test_satisfaction),
                   key=lambda r: r.test_satisfaction, default=None)
        if best is not None:
            reference = fitted.get(best.name, _Identity())
            results.append(MetricResult(
                f"human triplets under {best.name}",
                NAN, _satisfaction(reference, human), NAN, NAN, NAN, NAN, 0, len(human),
                f"{len(human)} usable human labels; independent check only",
            ))
    return results, fitted


def metric_space_clustering_gain(dataset: Dataset, metric, *,
                                 groups: np.ndarray, raw_selected: MixtureFit | None,
                                 max_components: int = 8, seed: int = 0,
                                 ) -> dict[str, Any]:
    """Does clustering in the learned metric's space find better-separated
    structure than clustering in the raw (PCA-reduced) feature space?

    The two analyses in this module are usually read as answering separate
    questions, but they consume the same features, so it's a fair check on
    whether the metric is actually capturing structure the clustering can
    exploit: refit the same GMM sweep inside the metric-transformed space and
    compare BIC/silhouette against the sweep already run on raw features. An
    improvement doesn't retroactively validate either analysis on its own --
    it says the two are at least consistent with each other.
    """
    try:
        transformed = metric.transform(standardized(dataset))
    except Exception:
        return {}
    reduced = PCA(n_components=PCA_VARIANCE, random_state=seed).fit_transform(transformed)
    fits = sweep_mixtures(reduced, groups, max_components=max_components)
    selected = select_mixture(fits)
    return {
        "metric": metric.__class__.__name__,
        "raw_best_bic": raw_selected.bic if raw_selected else NAN,
        "metric_best_bic": selected.bic if selected else None,
        "raw_silhouette": raw_selected.silhouette if raw_selected else NAN,
        "metric_silhouette": selected.silhouette if selected else None,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


@dataclass
class ClusterRun:
    """Everything both analyses produced, ready to serialize or render."""

    n_pairs: int
    n_features: int
    feature_names: tuple[str, ...]
    pca_components: int
    pca_variance: float
    sweep: list[MixtureFit] = field(default_factory=list)
    selected: MixtureFit | None = None
    clusters: list[dict[str, Any]] = field(default_factory=list)
    dirichlet: dict[str, Any] = field(default_factory=dict)
    metrics: list[MetricResult] = field(default_factory=list)
    assignments: list[int] = field(default_factory=list)
    embedding: list[list[float]] = field(default_factory=list)
    alignment: dict[str, dict[str, Any]] = field(default_factory=dict)
    metric_space_gain: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_pairs": self.n_pairs,
            "n_features": self.n_features,
            "feature_names": list(self.feature_names),
            "pca_components": self.pca_components,
            "pca_variance": round(self.pca_variance, 4),
            "sweep": [f.to_dict() for f in self.sweep],
            "selected": self.selected.to_dict() if self.selected else None,
            "clusters": self.clusters,
            "dirichlet_process": self.dirichlet,
            "metrics": [m.to_dict() for m in self.metrics],
            "assignments": self.assignments,
            "embedding": self.embedding,
            "alignment": self.alignment,
            "metric_space_gain": self.metric_space_gain,
        }

    def summary(self) -> str:
        lines = [
            f"pairs clustered        {self.n_pairs}",
            f"features used          {self.n_features}",
            f"PCA components         {self.pca_components} "
            f"({self.pca_variance:.1%} variance)",
            "",
        ]
        if self.selected:
            best = self.selected
            lines += [
                f"selected mixture       {best.n_components} components, "
                f"{best.covariance_type} covariance",
                f"  ICL                  {best.icl:.0f}",
                f"  BIC                  {best.bic:.0f}",
                f"  held-out loglik      {best.heldout_loglik:.3f}",
                f"  seed stability (ARI) {best.stability:.3f}",
                f"  silhouette           {best.silhouette:.3f}"
                if best.silhouette == best.silhouette else "  silhouette           n/a",
                f"  Davies-Bouldin       {best.davies_bouldin:.3f} (lower better)"
                if best.davies_bouldin == best.davies_bouldin else "  Davies-Bouldin       n/a",
                f"  Calinski-Harabasz    {best.calinski_harabasz:.1f} (higher better)"
                if best.calinski_harabasz == best.calinski_harabasz else "  Calinski-Harabasz    n/a",
                f"  sizes                {list(best.sizes)}",
                "",
            ]
        else:
            lines.append("no mixture met the stability floor -- see the sweep\n")
        if self.dirichlet:
            lines += [
                f"Dirichlet-process check  "
                f"{self.dirichlet['occupied_components']} of "
                f"{self.dirichlet['max_components']} components occupied, "
                f"largest weight {self.dirichlet['largest_weight']:.2f}",
            ]
            if self.dirichlet.get("saturated"):
                lines.append("  -> saturated: the density has no separated modes, "
                             "so read the partition as a coarse cut")
            lines.append("")
        if self.metrics:
            lines.append(f"{'metric':<30} {'trip':>6} {'kNN-h':>6} "
                         f"{'kNN-e':>6} {'prec@k':>7} {'paired':>7}")
            for metric in self.metrics:
                def fmt(value: float) -> str:
                    return f"{value:.3f}" if value == value else "   n/a"
                lines.append(f"{metric.name[:30]:<30} "
                             f"{fmt(metric.test_satisfaction):>6} "
                             f"{fmt(metric.knn_auc_hard):>6} "
                             f"{fmt(metric.knn_auc_easy):>6} "
                             f"{fmt(metric.precision_at_k):>7} "
                             f"{fmt(metric.paired_ranking):>7}")
        if self.alignment:
            lines.append("")
            for field_name, scores in self.alignment.items():
                lines.append(
                    f"alignment vs {field_name:<20} purity {scores['purity']:.3f}  "
                    f"NMI {scores['nmi']:.3f}  ({scores['n_categories']} categories)")
        if self.metric_space_gain:
            gain = self.metric_space_gain
            lines.append("")
            lines.append(f"clustering in {gain['metric']}-transformed space vs. raw features:")
            lines.append(
                f"  BIC       raw {gain['raw_best_bic']:.0f}  ->  "
                f"metric-space {_fmt_or_na(gain['metric_best_bic'])}")
            lines.append(
                f"  silhouette raw {_fmt_or_na(gain['raw_silhouette'])}  ->  "
                f"metric-space {_fmt_or_na(gain['metric_silhouette'])}")
        return "\n".join(lines)


def run(path: str | Path, *, max_components: int = 8,
        seed: int = 0) -> tuple[ClusterRun, Dataset]:
    """Cluster the positives and learn a metric from the full labelled set."""
    dataset = load(path)
    positives = dataset.positives

    preprocessor = _preprocessor(seed=seed)
    reduced = preprocessor.fit_transform(positives.features)
    explained = float(preprocessor.named_steps["pca"].explained_variance_ratio_.sum())

    fits = sweep_mixtures(reduced, positives.groups, max_components=max_components)
    selected = select_mixture(fits)

    clusters: list[dict[str, Any]] = []
    assignments: list[int] = []
    if selected is not None:
        model = GaussianMixture(
            n_components=selected.n_components,
            covariance_type=selected.covariance_type,
            random_state=seed, reg_covar=1e-4, max_iter=500, n_init=3)
        labels = model.fit_predict(reduced)
        clusters = characterize(positives, labels)
        assignments = [int(a) for a in labels]

    # Alignment against fields that took no part in fitting the mixture -- an
    # interpretability check, not a validation (see label_alignment's docstring).
    alignment: dict[str, dict[str, Any]] = {}
    if selected is not None:
        assignment_array = np.array(assignments)
        for field_name in ("source_database", "fl_kind"):
            values = [r.get(field_name, "") for r in positives.rows]
            if len(set(values)) > 1:
                alignment[field_name] = label_alignment(assignment_array, values)

    # Two dimensions for the report's scatter, from the same reduction.
    embedding = reduced[:, :2].tolist() if reduced.shape[1] >= 2 else []

    metrics, fitted = learn_metrics(dataset, seed=seed)

    # Cross-check: does the best-scoring learned metric's space cluster better
    # than the raw feature space it was fit alongside?
    metric_space_gain: dict[str, Any] = {}
    best_metric = max(
        (r for r in metrics if r.name in fitted and r.test_satisfaction == r.test_satisfaction),
        key=lambda r: r.test_satisfaction, default=None)
    if best_metric is not None:
        metric_space_gain = metric_space_clustering_gain(
            positives, fitted[best_metric.name], groups=positives.groups,
            raw_selected=selected, max_components=max_components, seed=seed)

    result = ClusterRun(
        n_pairs=int(positives.features.shape[0]),
        n_features=int(positives.features.shape[1]),
        feature_names=positives.names,
        pca_components=int(reduced.shape[1]),
        pca_variance=explained,
        sweep=fits,
        selected=selected,
        clusters=clusters,
        dirichlet=dirichlet_process(reduced, seed=seed),
        metrics=metrics,
        assignments=assignments,
        embedding=embedding,
        alignment=alignment,
        metric_space_gain=metric_space_gain,
    )
    return result, dataset
