# nlfl — comparing natural-language and formal statements

Parses a LaTeX blueprint statement and the Lean declaration that formalizes it
into one shared tree representation, regularizes both against a single symbol
vocabulary, projects both onto dependency graphs over mathematical entities, and
compares them with rule-based and structural metrics.

Everything is deterministic and rule-based. No language models are used anywhere
in the pipeline.

## Why this exists

The previous comparison was BPE subword set-overlap between the LaTeX and a
rule-informalized rendering of the Lean (`scripts/export-tools/get_features.py`).
Its own metadata calls the result a lower bound: `\leq` and "at most" barely
overlap as byte-pair pieces, so the metric measures spelling, not meaning.

Here both sides target one IR, so `LE.le`, `≤`, `\leq` and "at most" all reduce
to the canonical symbol `Le` before anything is compared.

## Pipeline

```
Lean declaration                          LaTeX blueprint statement
   │                                            │
   ├── statement  ─→ fl/lex ─→ fl/parse         ├── nl/segment  (prose | math spans)
   │      (surface spine: notation, names)      │        │
   │                                            │        ├── nl/mathlex   (formulas → IR)
   └── type_syntax ─→ fl/telescope              │        └── nl/depparse  (spaCy dep tree)
          (prune plumbing, recover binders)     │              │
                    │                           │              └── nl/cnl  (arcs → IR)
                    └──→ fl/decl ──┐            └──→ ground/nameindex ──┐
                                   ↓                                    ↓
                                 ir.Node ←── vocab.py (canonical symbols) ──→ ir.Node
                                   │                                    │
                                   └────────→ metrics/{rulebased,structural}
                                                        │
                                              pipeline → features.csv
                                                        │
                                                      eval → AUC vs negatives
```

## Design decisions, and the measurements behind them

Each of these was settled by measuring the 949-pair corpus, not by preference.

**Both Lean sources are needed.** `statement` is what a human wrote, but **58%**
of declarations use at least one variable bound only in a section `variable` line,
and one whole source database (237 of 949 pairs) exports the field empty. The
elaborated `type_syntax` is complete but has discarded the author's notation. So
the telescope supplies structure and the statement supplies provenance: binders
are tagged `fl:statement` when written down, `fl:telescope` when recovered.

**`type_pretty` is unusable.** It is the same elaborated content as `type_syntax`
serialized with de Bruijn indices (`HasSubset.Subset (Set #3) (Set.instHasSubset
#3) ...`) — same information, but needing a bespoke string parser.

**Extending lean-kg was unnecessary.** Raw signature `Syntax` would be ~441
nodes/decl (extrapolated from 13,800 real tactic `SyntaxRecord`s at 1.17
nodes/source-char) — heavier than pruned `type_syntax` on the median, and still
unable to contain section variables.

**Instance binders are constraints, not noise.** `[NormedAddCommGroup E]
[InnerProductSpace ℝ E] [CompleteSpace E]` is how Lean says "let $E$ be a Hilbert
space" — exactly what the prose states explicitly. Pruning them from the term
while keeping them as `TypeClass` nodes is the key move; 42.7% of `type_syntax`
globals are elaborator plumbing, and removing it cuts trees from mean 1461 nodes
(max 43,387) to mean 158 (max 1,226).

**One constant math placeholder, not numbered ones.** Numbered placeholders
(`Mvar1`, `Mvar2`, …) are each a distinct unknown word, so the tagger guesses
separately for each and lands on ADV/ADJ/X often enough to wreck the parse: over
221 real sentences, "Let ⟨math⟩ be" yielded the expected `nsubj` only 153/176
times. A single repeated token is tagged consistently (2081 PROPN vs 3 NOUN) and
raises that to 171/176.

**Greek folds to the Lean spelling.** `informalization/latex.py`'s tables are
inverted so `\gamma` in prose and `γ` in a Lean binder produce one IR name.
Without this, variable-overlap comparison is defeated by spelling.

## Coverage (measured, not assumed)

| stage | rate |
|---|---|
| `type_syntax` → IR | **949 / 949**, 0 unresolved de Bruijn indices |
| Lean surface statement parsed | **86.6%** (96.6% of `def`, 86.0% of `theorem`) |
| NL sentences matching a CNL rule | **92.0%** |
| LaTeX formulas fully resolved | **79.8%** |
| NL terms grounded to a formal name | **27.7%** |
| pairs with a truncated formal tree | **1.4%** (flagged per pair) |
| dependency graphs acyclic | **949 / 949** |
| declarations with genuine re-entrancy | **938 / 949** (mean 13 shared entities) |

Coverage is emitted per pair (`cov_*` columns) so a pair whose formal side did not
parse is identifiable as such rather than reading as disagreement between the
languages.

## Known limitation of grounding

Name matching resolves a *name*, and that is only sometimes what the two sides
share. "uniformly integrable" → `MeasureTheory.UniformIntegrable` works. But
"Hilbert space" and `InnerProductSpace` share no token beyond "space", so the
synonym gap is **unreachable by construction** — `test_ground.py` asserts this so
it cannot be quietly forgotten. And "bounded sequence" corresponds to an unfolded
predicate (`∀ i, ∃ M, ∀ n, ‖x i n‖ ≤ M`) with no constant of that name anywhere.

`Grounder` is a protocol precisely so a definition-body or embedding index (e.g.
the lean-finder server) can replace this without touching callers.

## Usage

```bash
python3 -m nlfl index                       # build the grounding name index (~45s)
python3 -m nlfl parse-fl --report           # Lean-side coverage and failure modes
python3 -m nlfl parse-nl --report           # NL-side coverage and rule firings
python3 -m nlfl compare --name komlos_convex_weights   # one pair, in detail
python3 -m nlfl features --out features.csv --relative # the feature table
python3 -m nlfl eval --out eval.json                   # AUC vs constructed negatives
python3 -m nlfl manifest                    # feature-manifest fragment
python -m unittest discover -s nlfl -t .    # tests
```

## Results

Measured on 949 positives, 840 hard negatives and 949 easy negatives.

**No single tree feature beats the existing subword baseline.** Its
`jaccard_text` reaches AUC 0.688 against hard negatives; the best tree feature
(`lex_c_nl_to_fl`) reaches 0.596. Raw BPE overlap is a very high-recall lexical
bag — it sees every identifier fragment, every notation character, all of the
prose — while this pipeline deliberately canonicalizes and prunes, so it carries
strictly less lexical information.

**The tree features are complementary, which is the result that matters.** Under
5-fold cross-validation held out *by natural-language statement*:

| feature set | vs hard negatives | vs easy negatives |
|---|---|---|
| baseline alone (2 features) | 0.690 | 0.902 |
| tree alone (40 features) | 0.652 | 0.888 |
| **baseline + tree (42)** | **0.744** | **0.960** |
| tree contribution | **+0.054** | **+0.059** |

So the structural view is not a replacement for lexical overlap, it is an
addition to it: combined, hard-negative discrimination rises from 0.690 to 0.744.
Grouping the folds by statement matters — one statement contributes a positive and
two negatives sharing identical NL text, so ungrouped folds leak.

Strongest individual contributors against hard negatives, in order:
`lex_c_nl_to_fl` (0.596), `lex_dice`/`lex_jaccard` (0.588),
`symbol_relation_agreement` (0.586), `lex_c_fl_to_nl` (0.584),
`name_variable_overlap` (0.568), `struct_wl_cosine_named` (0.557).

Pure quantifier-structure features (`quant_*`) and tree edit distance are close to
chance on hard negatives (0.49–0.52). That is interpretable rather than
surprising: two lemmas from the same module usually have similar quantifier
skeletons, so the skeleton cannot tell them apart. It carries information about
whether a statement was formalized *faithfully in shape*, not about which lemma is
which — a different question from the one this evaluation asks.

## Clustering and metric learning

`python3 -m nlfl cluster --features nlfl_features.csv`

**Mixtures.** Component count is selected on three criteria that must agree — ICL,
held-out log-likelihood with folds grouped by statement, and seed stability (mean
pairwise ARI over five seeds). Stability is applied as a *filter before* the
criterion, so a well-scoring but seed-dependent partition can never win. Selected:
**3 components, full covariance**, ARI 0.844, sizes 434 / 74 / 441.

**But there are no separated modes.** A Dirichlet-process mixture given 20
components occupies all 20, largest weight 0.12; raising the budget raises the
count. The density is a continuum, and the silhouette of 0.171 agrees. Read the
partition as a coarse cut, not as three latent types. Clusters 0 and 2 split on
alignment quality (mean TED 0.81 vs 0.62); cluster 1 is **47% definitions against
12% corpus-wide**, a 3.8× enrichment, driven by `size_log_ratio` at +1.31σ.

**Metrics.** Scored by held-out triplet satisfaction, kNN AUC per negative class,
and the paired same-statement ranking — the hard test, where both items share
identical prose so topic gives no help.

| metric | triplet | kNN (hard) | paired |
|---|---|---|---|
| Euclidean (no learning) | 0.433 | 0.622 | 0.401 |
| Covariance (unsupervised) | 0.444 | 0.591 | 0.432 |
| SCML (corpus triplets) | 0.487 | 0.513 | 0.511 |
| **ITML (corpus pairs)** | **0.534** | 0.604 | **0.554** |

ITML beats the baseline and remains far from usable. SCML **degenerates**: its L1
penalty zeroes every basis weight at the default beta, leaving a rank-0 transform;
the least-regularized fit that survives is rank 1 of 38. `is_degenerate` detects
this so a collapsed metric reports `n/a` rather than a misleading 0.000.

**The instructive failure.** The first triplet construction drew the negative from
the anchor's *own* statement, to force the metric to learn correctness rather than
topic. It does the opposite: a pair and its same-statement negative share identical
prose, so they agree on every NL-side feature and sit at mean distance **4.77**,
while two genuine pairs from different statements sit at **9.06** — 91% of those
triplets were unsatisfiable by construction. In the absolute feature space,
*which statement this is* dominates *whether the pairing is right*. That is why the
existing manifest uses within-statement transforms, and why the same-statement
question is now posed separately as the paired ranking test.

## Evaluation method

The corpus is all positives, so negatives are constructed:

- **hard negatives** — a different declaration from the **same Lean module**: same
  topic, same notation, wrong statement. This is the discrimination that matters;
  a metric that only separates measure theory from number theory has learned the
  subject, not the formalization.
- **easy negatives** — cross-project pairs.

Both classes are scored through the same code path as the positives, so a score
difference cannot be an artifact of how it was computed. AUC is exact from rank
statistics, and direction is reported rather than hidden behind
`max(auc, 1 - auc)` — a feature that works with its sign flipped is a finding.

Supervised metric learning is under-determined here: `triplet_labels.jsonl` has
107 rows but only 42 usable (65 skips) against 14 metric-facing features, so
unsupervised separation carries the evaluation and triplet results are
confirmatory at best.

## Feature output

34 comparison features plus 8 coverage columns per pair, in blocks named to extend
`.codex_sandbox/nonbipartite_research/experiments/feature_manifest.json`:
`tree_quant`, `tree_symbol`, `tree_name`, `tree_shape`, `tree_struct`,
`tree_parse_quality`, `tree_coverage`, `tree_rel`.

`--relative` adds `rel_rank__*` / `rel_z__*` within-statement transforms, matching
that manifest's `*_rel` convention: a formalization is judged against the
alternatives for the *same* statement, since several declarations often formalize
one lemma.

## Reused rather than reimplemented

- `informalization/rules.py` — `CORE_OPERATORS` (asserted covered by `vocab.py`),
  `normalize_identifier`, `display_binder_name`
- `informalization/latex.py` — `GREEK`, `SUBSCRIPTS`, `SUPERSCRIPTS`
- `informalization/surface.py` — `parse_surface` strict validator, and its
  JSONPath anchors
- `scripts/export-tools/get_features.py` — the blueprint-scaffold regex, kept
  byte-identical so the two stages cannot drift
