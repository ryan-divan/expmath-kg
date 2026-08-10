# `sinkhorn` — blueprint statements to Lean declarations, as optimal transport

Given the name of a Neo4j database, propose which Lean declaration formalises
which blueprint statement, and write the result back as `:FORMALIZES` edges.

```bash
python -m sinkhorn.run --database carleson                 # dry run, prints what it would write
python -m sinkhorn.run --database carleson --write         # actually write the edges
python -m sinkhorn.run --database mydb --index carleson    # reuse an existing LeanFinder index
python -m sinkhorn.run --database mydb --rollback          # undo
```

The database is chosen per call; the address and credentials come from the
repository `.env` (`NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`).

**`--index` names a LeanFinder index.** It defaults to the database name. If no
such index exists, one is built — corpus via `kg_corpus.py`, FAISS index via
`build_index.py` — which costs one encoder pass over every declaration.

**Dry run is the default.** `--write` is required to mutate the database.

---

## What it does

| stage | module | what happens |
|---|---|---|
| 1 | `prepare` | LeanFinder embeds statements (query encoder) and declarations (document encoder); returns cosine + reciprocal-rank matrices |
| 2 | `score` | leave-one-project-out GBM → dense `P(formalises)` for every pair |
| 3 | `transport` | entropic partial OT with dustbins, solved by Sinkhorn; decision read out of the plan |
| 4 | `icm` | energy descent, abstentions locked |
| 5 | `db` | `MERGE (:LeanDeclaration)-[:FORMALIZES]->(:NaturalLanguageEntity)` |

The method proper is stages 3–4.

**Transport.** The score matrix is augmented with a dustbin row and column priced
at `z`, divided by `eps`, and Sinkhorn is run in the log domain (Cuturi 2013;
dustbins as in SuperGlue, Sarlin et al. 2020). Then, for each statement:

```
keep declaration c   iff   P[i,c] > gamma · P[i,dustbin]
```

The dustbin mass is that statement's *own* reference level, computed by the
iteration rather than supplied — so one comparison gives both **abstention**
(nothing clears the bar) and **multiplicity** (several do), with no argmax, no
second round, and no per-project threshold.

Rows are coupled with no relation between statements anywhere in the model.
Writing `logP[i,c] = S[i,c]/eps + u_i + v_c`, the rule above is exactly
`S[i,c] > z + eps·(log γ − (v_c − v_bin))`: the row potential **cancels**, and all
cross-statement information arrives through `v_c`, a per-column price set by
aggregate demand. Against a flat global threshold that coupling is worth
**+0.0135 F2** (CI [+0.0086, +0.0187]).

**Energy descent.** A recall-preserving precision filter, not an optimiser: it
receives ~2900 candidate edges at 47.6% precision / 82.3% recall and removes ~900,
94% of them false. Worth **+0.0131** over the best single-stage threshold that is
allowed to retune.

---

## Numbers

Six annotated projects, 1932 statements, 1680 true edges, leave-one-project-out:

| | F2 | F1 | precision | recall |
|---|---|---|---|---|
| **this pipeline** | **0.7646** | 0.7106 | 0.6376 | 0.8054 |
| raw LeanFinder cosine, top-1 | 0.6484 | — | — | — |

`+0.116 absolute / +17.9% relative` over the retrieval baseline, dominant on both
precision and recall.

Read that as: **about a third of what it proposes is wrong**, and it declines to
guess on roughly one statement in six. It is a proposal engine for human review,
not an oracle.

Two scoring conventions exist and they differ by more than any modelling choice.
Counting predictions on unannotated statements as false positives (the shipped
convention, used above) gives 0.7646; dropping those rows gives **0.7861**. State
which one you mean.

---

## What it does badly

**A corpus unlike the six.** On `equational-theories` — 47k declarations that are
near-identical algebraic laws — retrieval alone caps recall at 0.53 and the
pipeline scores **F2 0.21**. The failure is in the encoder, not the assignment: a
bi-encoder trained on analysis and number theory cannot separate `Equation1571`
from `Equation1572`.

That failure has a **label-free** signature, which every run prints before the
write step: the median best-in-row score is 0.757 there against 0.876-0.998
across the six, and the run warns below 0.85. Retrieval quality itself is not
reported, because measuring it needs an answer key and the databases this tool
exists for generally have none. Abstention rate is printed but never warned on --
it does not discriminate: brownian-motion abstains on 39.7% of statements and is
fine (57% of them are unannotated), while the failing corpus abstains on 37.3%.

**It is tuned for F2**, which weights recall 4×. Under F1 several much simpler
decoders beat it — plain top-1 by plan mass scores F1 0.7477 against this
pipeline's 0.7106. If you care about precision, this is the wrong configuration.

**It cannot be improved by optimising harder.** The descent already sits at its
energy's global optimum (multi-start, basin-hopping and annealing move the energy
0.024% and make F2 *worse*), and its weights are already the LOPO optimum.

---

## Provenance and safety

Predicted edges carry `source: 'sinkhorn'`, the `score`, a `run_id`, and
`created_at`. Provenance is written `ON CREATE` only, so an edge that already
exists from human annotation is never relabelled as a prediction. `MERGE` on the
pair makes re-running idempotent. `--rollback [--run-id ID]` removes edges this
tool created and nothing else.

Keeping predictions separable from annotations matters: the annotated `\lean{}`
edges are the answer key for every evaluation in this work, and predictions
indistinguishable from them would silently destroy it.

---

## Configuration

`config.py` holds every hyperparameter, frozen, with the provenance of each. They
were selected leave-one-project-out and are not intended to be tuned per database
— in particular `TOP_K` is fixed because letting folds choose it cost 0.0050 in
transfer, and `LAM_REL = 0` because the blueprint's `\uses` edges are not an
admissible signal (note that `energy.model.Weights` defaults it to `0.03`).

## Requirements

`neo4j`, `python-dotenv`, `xgboost`, `scikit-learn`, `scipy`, `numpy`, `pandas`,
plus LeanFinder's own dependencies (`torch`, `transformers`, and `faiss` for index
building).

Run `python -m sinkhorn.selftest` to check the vendored method against the
reference numbers before trusting a run.

### Self-containment

All the *code* this package needs lives inside it. Nothing here imports from
`energy/` or `scripts/blueprint_generation/`:

| path | what | origin |
|---|---|---|
| `_energy/` | the energy and its data loader (`data.py`, `model.py`) | vendored from `energy/`, imports made relative |
| `_vendor/shared/`, `_vendor/gbm_v2/` | the GBM v2 feature builders and fold trainer | vendored verbatim from `scripts/blueprint_generation/`; the directory depth is mirrored so their `parents[3]` still resolves to the repository root |
| `data/category_a.csv.gz` | the pair scorer's training labels, 57600 × 20 | gzipped copy of `formalizes_gbm_v2/category_a.csv` (15.1 MB → 3.8 MB); `pandas` reads it transparently and the frames compare equal |

`score.py` still prefers `formalizes_gbm_v2/category_a.csv` when it exists, so a
regenerated label file wins over the packaged one.

What is **not** carried here, because it is a build artefact rather than source:
the per-project `.npz` matrices (`export/`, mirrored under `Google Drive
Download/…/similarity matrices/`) and the LeanFinder corpus and FAISS index
(`lean-finder/data/`). Together those are hundreds of MB to several GB. Stage 1
rebuilds them from the graph:

```
python lean-finder/kg_corpus.py      --database <db> --out lean-finder/data/<corpus>.jsonl
python lean-finder/build_index.py    --inputs lean-finder/data/<corpus>.jsonl \
                                     --outputs lean-finder/data/<corpus>.index --devices mps
python -m sinkhorn.run --database <db> --index <corpus>     # stage 1 does the rest
```

Note that the **database** name and the **corpus/index** name need not match — the
mathlib graphs are `mathlib-4.28` against a corpus named `mathlib4_28_0` — which is
why `--index` exists and why the corpus name is threaded separately all the way
down to the feature builder.

## Test status

`selftest` passes: stages 2–4 reproduce the reference counts **exactly**
(TP 1353 / FP 769 / FN 327, F2 0.7651) on all six annotated projects, both from
the live scorer and from cached scores, and it asserts per project that no
project appears in its own training set.

**Stages 1 and 5 have now been exercised against a live instance.** On the
`mathlib-4.28` graph (87 statements, 496067 declarations) stage 1 built
`export/mathlib-4.28.npz` (79 × 224722) through LeanFinder, and stage 5 wrote 57
`:FORMALIZES` edges, verified in the database as
`source='sinkhorn', run_id='mathlib-4.28-20260808T155014'` with no pre-existing
edges disturbed. The Cypher and the identifier conventions (`n.uid` / `n.id` for
statements, `l.name` for declarations) held against the shipped schema.

The first run on any new database should still be a **dry run**. That mathlib run
is the reason why: it tripped the health check (median best-in-row 0.786 against
the 0.85 floor and a 0.96 reference, abstention 30.4% against 17%) and inspection
of the proposals bore the warning out — a few correct (`mul_nonpos_iff` for
*a≤0, b≥0 ⟹ ab≤0*), many matched on surface form
(`Combinatorics.Line.diagonal_apply` for a "diagonal map",
`SchwartzMap.laplacian_eq_sum` for a *graph* Laplacian identity). The check is
doing its job; matching a bespoke blueprint against all of Mathlib is a harder
problem than matching one against its own project corpus, which is the regime the
0.96 reference comes from.
