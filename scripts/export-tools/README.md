# export-tools

Pipeline for exporting `:FORMALIZES` data (NaturalLanguageEntity <-
FormalLanguageEntity) out of Neo4j and into two local GUIs for manually
reviewing it: `classify_formalizes.py` (classify each pair as FORMALIZES /
WEAKLY_FORMALIZES / NEITHER) and `label_triplets.py` (weakly-supervised
metric-learning triplet labeling).

## The pipeline

```
Neo4j (one database per project)
        |
        |  export_subgraphs.py  (per-database FORMALIZES subgraph query)
        v
formalizes_multi_export/<database>/subgraphs.json
        |
        |  get_pairs.py  (flatten to one record per FORMALIZES edge)
        v
formalizes_multi_export/<database>/pairs.json
        |
        |  combine across all configured databases, tag source_database
        v
formalizes_multi_export/combined_pairs.json  <-- classify_formalizes.py / label_triplets.py read this
        |
        |  get_features.py  (Family A/C feature construction, rules informalizer)
        v
formalizes_multi_export/combined_features.csv (+ _metadata.md)
        |
        |  metric_learning.py  (NOT currently automated -- see Known gaps below)
        v
formalizes_multi_export/combined_metric_learning.png
```

`sync_formalizes_export.py` runs everything from the second box down in one
command.

## Feature columns (`combined_features.csv`)

Family A (textual containment) and Family C (structural degree) columns are
documented inline in `get_features.py`. In addition, `nl_subkind`/`fl_kind`
(the NL blueprint environment and the Lean declaration kind) are one-hot
encoded into `nl_subkind_*`/`fl_kind_*` dummy columns -- the vocabulary is
discovered from whichever values are actually present in the corpus each run
(`discover_categorical_columns()` in `get_features.py`), not hardcoded, so a
newly-added dataset's kinds/subkinds appear as new columns automatically. One
value per group (alphabetically first) is dropped as the reference level
(standard dummy-coding, keeps the design matrix full rank); see
`combined_features_metadata.md`'s "nl_subkind / fl_kind one-hot columns"
section for which value that was on any given run. `metric_learning.py`
picks these columns up automatically by name prefix
(`metric_facing_columns()`), so no changes are needed there when the
vocabulary changes.

These were added as one-hot columns rather than a pre-trained embedding
deliberately: kind/subkind cardinality is small (a handful of Lean
elaboration kinds, a handful of blueprint environments), and a linear
Mahalanobis metric over one-hot columns already lets the learned metric
(`Covariance`/`SCML`) pick up a per-(nl_subkind, fl_kind) interaction weight
via the off-diagonal terms of its metric matrix -- exactly the signal that
matters (e.g. nl_subkind=definition paired with fl_kind=theorem is very
different from nl_subkind=corollary paired with fl_kind=theorem, even though
neither pair is textually "equal"), without needing a separately-trained
embedding.

## `formalizes_multi_export/` is local-only; labels live in `formalizes_labels/`

Everything under `formalizes_multi_export/` is derived -- rebuildable from
Neo4j (plus a deterministic feature-construction pass) in well under a
minute, so it's gitignored rather than committed. A fresh clone won't have
this directory at all until you run `sync_formalizes_export.py` yourself
(with `NEO4J_DATABASES` set and Neo4j reachable).

The one thing that *isn't* derived -- your actual labeling work from
`classify_formalizes.py`/`label_triplets.py` -- lives in `formalizes_labels/`
instead, which **is** tracked. Nothing rebuilds a label you made by hand, so
it doesn't belong in the ignored, disposable directory.

## The single source of truth: `NEO4J_DATABASES`

Which databases feed the two GUIs is controlled by **one** field: the
`NEO4J_DATABASES` variable in `.env` (repo root), a comma-separated list of
Neo4j database names, e.g.:

```
NEO4J_DATABASES=brownian-motion,ergodic-theory,localic-caratheodory-extensions,carleson,equational-theories,pfr,sphere-eversion
```

This is per-user (like the other `NEO4J_*` vars) and gitignored -- everyone
running this pipeline sets their own list. Nothing else in the codebase
hardcodes a database list; `classify_formalizes.py`/`label_triplets.py`
discover which databases are actually present by scanning the data itself
(so they need no changes when the configured list changes).

## Adding a new dataset

1. Load the project's data into Neo4j as its own named database (whatever
   KG-import step you already use per project -- not part of this pipeline).
2. Add its name to `NEO4J_DATABASES` in `.env`.
3. Run:
   ```
   cd scripts/export-tools
   python sync_formalizes_export.py --only <new-db-name>
   ```
   (`--only` just re-exports that one database from Neo4j, faster than
   redoing all of them; omit it to refresh everything. Either way,
   `combined_pairs.json`/`combined_features.csv` are always rebuilt from the
   *full* configured list, not just `--only`'s subset.)
4. Restart `classify_formalizes.py` / `label_triplets.py` if either was
   already running -- they load the combined data into memory once at
   startup, so a running instance won't see new data until you stop
   (Ctrl-C) and rerun it.

## Removing a dataset

1. Delete its name from `NEO4J_DATABASES` in `.env`.
2. Run `python sync_formalizes_export.py --offline` -- no Neo4j needed,
   this just regenerates `combined_pairs.json`/`combined_features.csv` from
   whichever databases are still configured.
3. Its `formalizes_multi_export/<name>/` folder is deleted automatically
   (this cleanup runs before the Neo4j/offline branch, so it happens
   regardless of `--offline`/`--only`).
4. Restart the GUIs.

## What gets updated, and what doesn't

Every `sync_formalizes_export.py` run rebuilds:
- `formalizes_multi_export/<database>/{subgraphs,pairs}.json` for whichever
  databases it re-exported from Neo4j (`--only` scopes this; skipped
  entirely with `--offline`).
- `formalizes_multi_export/combined_pairs.json` -- always, from the full
  `NEO4J_DATABASES` list.
- `formalizes_multi_export/combined_features.csv` (+ `_metadata.md`) --
  always, unless `--skip-features`. Uses the deterministic rules
  informalizer; updates `cache/informalized_cache.json` (only newly-seen FL
  nodes are re-informalized, so reruns are fast).

**Not** rebuilt automatically:
- `combined_features_llm.csv` (+ `_metadata.md`) -- pass
  `--with-llm-features` to also build this with the LLM informalizer.
  Requires `pip install torch transformers peft` and the local
  `final_adapter/` LoRA checkpoint, and is much slower than the rules path
  (full inference pass over every distinct FL node). Left as its last
  manually-generated snapshot otherwise.
- `combined_metric_learning.png` / `combined_metric_learning_llm.png` /
  `metric_learning_scml*.png` (`metric_learning.py`'s plots) -- **known
  broken** on this environment: the installed `metric_learn` (0.7.0, its
  latest release) calls scikit-learn's `check_array()` with a kwarg name
  (`force_all_finite`) that current scikit-learn removed (renamed to
  `ensure_all_finite`). Fixing it means downgrading scikit-learn, which
  isn't done automatically here since this is a shared, non-project-scoped
  Python environment -- downgrading it could affect other work. If you want
  these plots, either downgrade scikit-learn yourself (e.g.
  `pip install "scikit-learn<1.6"` in an isolated venv) or wait for a
  `metric_learn` release that fixes it, then run
  `metric_learning.py formalizes_multi_export/combined_features.csv -o
  formalizes_multi_export/combined_metric_learning.png --triplets
  formalizes_labels/triplet_labels.jsonl` manually (add `--triplets`
  and a custom `-o` to reproduce the `metric_learning_scml*.png` variants).

`per_database_summary.csv/json`, `nmf_clusters.json`,
`cluster_separation.json`, `feature_separation.json`, and
`excluded_pairs.json` used to exist in `formalizes_multi_export/` too, but
were removed -- no script in this repo ever produced them (confirmed via a
repo-wide search for those filenames), so they were one-off exploratory
outputs with no way to regenerate them if lost or outdated.

## The two GUIs

- `classify_formalizes.py` -- one `:FORMALIZES` pair at a time; classify as
  FORMALIZES / WEAKLY_FORMALIZES / NEITHER. Two browsing orders: "clustered
  by NL" (random order, but siblings competing to formalize the same
  statement stay adjacent) and "completely random".
- `label_triplets.py` -- three instances at a time (anchor + two
  candidates) for weakly-supervised metric-learning triplet labeling
  (`metric_learning.py --triplets`).

Both: local `http.server` GUI (no external network dependency except the
KaTeX CDN for math rendering), autosave to a JSONL output file under
`formalizes_labels/` (tracked, resumable across sessions), and read
`combined_pairs.json` fresh each time they start -- restart after any
`sync_formalizes_export.py` run to see new data.
