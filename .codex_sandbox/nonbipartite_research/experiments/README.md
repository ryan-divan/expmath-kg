# Sandboxed metric-learning experiments

This directory is isolated from project code. `run_experiments.py` reads the
existing exports under `formalizes_multi_export/` and writes only here.

Run from the repository root:

```bash
env PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/expmath-mpl \
  .venv/bin/python \
  .codex_sandbox/nonbipartite_research/experiments/run_experiments.py
```

Primary outputs:

- `experiment_report.md`: conclusions and diagnostics.
- `pair_feature_table.csv` / `feature_manifest.json`: 88 features in seven
  auditable blocks.
- `clustering_results.csv`: stability and leakage measures for 35
  representation/k combinations.
- `cluster_assignments.csv`, `cluster_profiles.json`, and
  `role_structure.json`: selected consensus solution and interpretation.
- `metric_learning_aggregate.csv`: repeated component-disjoint comparison of
  Euclidean, shrinkage Mahalanobis, diagonal, ITML, and SCML metrics.
- `active_constraint_queue.csv`: 60 proposed behavioral comparisons to label
  `same`, `different`, or `uncertain`.

The acquisition type in the constraint queue is a model proposal, not a gold
label. The labeling question is whether two NL--FL pairs require the same
resolution behavior, not whether they concern similar mathematics.
