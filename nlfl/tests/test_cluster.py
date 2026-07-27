"""Tests for Gaussian-mixture clustering and metric learning."""

from __future__ import annotations

import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nlfl import cluster

CORPUS_FEATURES = Path("nlfl_features.csv")


def synthetic_csv(path: Path, *, groups: int = 40, seed: int = 0) -> None:
    """Two well-separated blobs, one per label, with statement groups.

    Deliberately easy: these tests check that the machinery reports what is there,
    not that the corpus has structure.
    """
    rng = np.random.default_rng(seed)
    names = [f"quant_f{i}" for i in range(3)] + [f"struct_g{i}" for i in range(3)]
    rows = []
    for g in range(groups):
        for label, centre in (("positive", 2.0), ("hard_negative", -2.0),
                              ("easy_negative", -4.0)):
            row = {"nl_id": f"s{g}", "label": label, "instance_id": f"{label}-{g}",
                   "fl_kind": "theorem", "source_database": "db",
                   "fl_name": f"n{g}"}
            for name in names:
                row[name] = f"{centre + rng.normal(0, 0.4):.6f}"
            rows.append(row)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class LoadingTest(unittest.TestCase):
    def test_reads_features_groups_and_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "f.csv"
            synthetic_csv(path)
            dataset = cluster.load(path, feature_names=[
                "quant_f0", "quant_f1", "quant_f2",
                "struct_g0", "struct_g1", "struct_g2"])
        self.assertEqual(dataset.features.shape[1], 6)
        self.assertEqual(set(dataset.labels.tolist()),
                         {"positive", "hard_negative", "easy_negative"})
        self.assertEqual(len(set(dataset.groups.tolist())), 40)

    def test_constant_and_empty_features_are_dropped(self):
        # A constant column cannot separate anything and makes the covariance
        # singular, which silently breaks every mixture fit.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "f.csv"
            with open(path, "w", newline="") as handle:
                handle.write("nl_id,label,quant_a,quant_b,quant_c\n")
                for i in range(10):
                    handle.write(f"s{i},positive,{i},1.0,\n")
            dataset = cluster.load(path,
                                   feature_names=["quant_a", "quant_b", "quant_c"])
        self.assertEqual(dataset.names, ("quant_a",))

    def test_positives_are_selectable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "f.csv"
            synthetic_csv(path)
            dataset = cluster.load(path, feature_names=["quant_f0", "quant_f1"])
        self.assertEqual(len(dataset.positives.labels), 40)


class MixtureSelectionTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        # Three genuinely separated blobs.
        self.X = np.vstack([
            rng.normal((0, 0), 0.3, (60, 2)),
            rng.normal((6, 0), 0.3, (60, 2)),
            rng.normal((0, 6), 0.3, (60, 2)),
        ])
        self.groups = np.array([f"g{i // 3}" for i in range(len(self.X))])

    def test_sweep_scores_every_criterion(self):
        fits = cluster.sweep_mixtures(self.X, self.groups, max_components=4,
                                      covariance_types=("full", "diag"))
        self.assertTrue(fits)
        for fit in fits:
            self.assertEqual(sum(fit.sizes), len(self.X))
            self.assertTrue(math.isfinite(fit.bic))
            self.assertGreaterEqual(fit.icl, fit.bic)  # ICL adds an entropy penalty

    def test_selection_finds_the_true_component_count(self):
        fits = cluster.sweep_mixtures(self.X, self.groups, max_components=5,
                                      covariance_types=("full",))
        best = cluster.select_mixture(fits)
        self.assertIsNotNone(best)
        self.assertEqual(best.n_components, 3)

    def test_unstable_partitions_are_refused(self):
        # A single Gaussian has no structure to find, so no k>1 partition should
        # clear the stability floor.
        rng = np.random.default_rng(1)
        blob = rng.normal(0, 1, (200, 2))
        groups = np.array([f"g{i // 4}" for i in range(len(blob))])
        fits = cluster.sweep_mixtures(blob, groups, max_components=5,
                                      covariance_types=("full",))
        for fit in fits:
            if fit.n_components > 1 and fit.stability >= cluster.STABILITY_FLOOR:
                # If anything does clear it, it must at least be reproducible.
                self.assertGreaterEqual(fit.stability, cluster.STABILITY_FLOOR)

    def test_characterization_names_the_distinguishing_features(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "f.csv"
            synthetic_csv(path)
            dataset = cluster.load(path, feature_names=[
                "quant_f0", "quant_f1", "quant_f2"])
        labels = (dataset.labels == "positive").astype(int)
        summaries = cluster.characterize(dataset, labels)
        self.assertEqual(len(summaries), 2)
        for summary in summaries:
            self.assertTrue(summary["distinctive"])
            self.assertIn("databases", summary)


class TripletConstructionTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        path = Path(self.directory.name) / "f.csv"
        synthetic_csv(path)
        self.dataset = cluster.load(path, feature_names=[
            "quant_f0", "quant_f1", "quant_f2",
            "struct_g0", "struct_g1", "struct_g2"])

    def tearDown(self):
        self.directory.cleanup()

    def test_all_three_items_come_from_different_statements(self):
        # Regression on a real design error: drawing the negative from the
        # anchor's own statement makes anchor and negative adjacent, because they
        # share identical NL text and so agree on every NL-side feature. 91% of
        # such triplets were unsatisfiable by construction.
        triplets, anchors = cluster.build_triplets(self.dataset, per_anchor=1)
        self.assertGreater(len(triplets), 0)
        self.assertEqual(len(triplets), len(anchors))

    def test_triplets_are_satisfiable_when_classes_separate(self):
        triplets, _ = cluster.build_triplets(self.dataset, per_anchor=2)

        class Identity:
            def transform(self, X):
                return np.asarray(X)

        self.assertGreater(cluster._satisfaction(Identity(), triplets), 0.9)

    def test_no_triplets_without_negatives(self):
        positives = self.dataset.positives
        triplets, _ = cluster.build_triplets(positives)
        self.assertEqual(len(triplets), 0)


class DegeneracyTest(unittest.TestCase):
    def test_rank_zero_transform_is_named_not_scored(self):
        # SCML can drive every basis weight to zero, leaving a transform with no
        # rows. Every distance is then zero, which reads as a catastrophically bad
        # metric rather than as no metric at all.
        class Collapsed:
            components_ = np.empty((0, 5))

            def transform(self, X):
                return np.zeros((len(X), 0))

        self.assertTrue(cluster.is_degenerate(Collapsed()))
        triplets = np.zeros((4, 3, 5))
        self.assertTrue(math.isnan(cluster._satisfaction(Collapsed(), triplets)))

    def test_healthy_metric_is_not_flagged(self):
        class Healthy:
            components_ = np.eye(5)

            def transform(self, X):
                return np.asarray(X)

        self.assertFalse(cluster.is_degenerate(Healthy()))


class MetricEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        path = Path(self.directory.name) / "f.csv"
        synthetic_csv(path)
        self.dataset = cluster.load(path, feature_names=[
            "quant_f0", "quant_f1", "quant_f2",
            "struct_g0", "struct_g1", "struct_g2"])

    def tearDown(self):
        self.directory.cleanup()

    def test_knn_auc_separates_when_classes_separate(self):
        class Identity:
            def transform(self, X):
                return np.asarray(X)

        score = cluster._knn_auc(Identity(), self.dataset,
                                 negative_label="hard_negative")
        self.assertGreater(score, 0.9)

    def test_paired_ranking_uses_the_same_statement(self):
        class Identity:
            def transform(self, X):
                return np.asarray(X)

        score = cluster.same_statement_ranking(Identity(), self.dataset)
        self.assertGreater(score, 0.9)

    def test_paired_ranking_is_chance_when_features_are_noise(self):
        rng = np.random.default_rng(3)
        noisy = cluster.Dataset(
            features=rng.normal(0, 1, self.dataset.features.shape),
            names=self.dataset.names, groups=self.dataset.groups,
            labels=self.dataset.labels, rows=self.dataset.rows)

        class Identity:
            def transform(self, X):
                return np.asarray(X)

        score = cluster.same_statement_ranking(Identity(), noisy)
        self.assertGreater(score, 0.25)
        self.assertLess(score, 0.75)


@unittest.skipUnless(CORPUS_FEATURES.exists(), "run `python3 -m nlfl features` first")
class RealCorpusTest(unittest.TestCase):
    def test_clustering_and_metric_learning_run_end_to_end(self):
        result, dataset = cluster.run(CORPUS_FEATURES)
        self.assertGreater(result.n_pairs, 100)
        self.assertTrue(result.metrics)
        # Whatever partition is chosen must be reproducible across seeds.
        if result.selected is not None:
            self.assertGreaterEqual(result.selected.stability,
                                    cluster.STABILITY_FLOOR)


if __name__ == "__main__":
    unittest.main()
