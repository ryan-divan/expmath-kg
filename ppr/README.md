# `ppr/` — recreating a blueprint's formalisation edges by graph-assisted search

Reconstruct the `\lean{}` half of a blueprint from the other signals in the
graph: for each natural-language statement, which Lean declarations formalise
it. The retrieval path is the PPR slide's:

```
a) retrieve the semantic top-k by embedding search        k = 20
b) use them as query-specific graph anchors
c) construct a weighted seed distribution s by Reranker first
d) run sparse personalised PageRank   p <- r s + (1-r) p P,   r = 0.15
e) select the top-N graph nodes                           N = 100
f) merge and rerank the union   S = S_rerank + a * S_z-rank,  a = 0.005
```

with the walk matrix specified for this repository: **not** the dependency
graph, but the same declaration nodes wired by six edge features — source-order
proximity, direct dependency, dependency overlap, LeanFinder FL–FL cosine, name
token containment, and exact keyword match (`ppr/features.py`).

## Headline

**The one thing that beats the cosine at top-1 is Hungarian assignment, and it
is not PPR.** Replacing the per-row cosine top-k with `k` rounds of global
one-to-one assignment (`ppr/hungarian.py`) cuts GED@1 on four of five projects,
including the held-out set:

| GED@1 | cosine | Hungarian | | F2@1 | cosine | Hungarian |
|---|---|---|---|---|---|---|
| pfr | 167 | **139** | −28 | | 0.5973 | **0.6558** |
| brownian-motion | 139 | **117** | −22 | | 0.7237 | **0.7641** |
| ergodic-theory | 243 | **229** | −14 | | 0.7772 | **0.7877** |
| carleson *(held out)* | 198 | **188** | −10 | | 0.4679 | **0.4902** |
| sphere-eversion | 70 | 72 | +2 | | 0.4780 | 0.4651 |

Pooled that is 817 → 745, an 8.8% cut in GED@1 over 1529 true edges, from
nothing but reading the *same* cosine matrix globally instead of row by row.

> **All pooled figures in this README exclude `localic-caratheodory`**, which is
> bad data: 30 annotated statements, all of truth-set size 1, so a single edge
> moves any rate by 0.033. Five projects, 1529 true edges.

**A second free signal stacks on top of it: the kind-agreement prior**
(`ppr/prior.py`). A blueprint `definition` is formalised by a Lean `def`, a
`lemma` by a `theorem`, and the embedding has no idea — it reads two pieces of
text. Kind agreement holds on 0.92–0.98 of true edges against 0.79–0.94 of the
candidates they were drawn from, so it is a usable tilt. Adding
`0.02 × kind_bonus` to the score matrix before the assignment:

| GED@1 | cosine | +kind | Hungarian | **Hungarian + kind** |
|---|---|---|---|---|
| ergodic-theory | 243 | 227 | 229 | **215** |
| brownian-motion | 139 | 135 | 117 | **111** |
| pfr | 167 | 163 | 139 | **135** |
| carleson *(held out)* | 198 | 198 | 188 | **188** |
| sphere-eversion | 70 | 64 | 72 | **58** |
| **pooled** | **817** | 787 | 745 | **715** |

817 → 715 is a **12.5% cut in GED@1**, with no model, no API and no LLM. The
weight was chosen on the dev pair alone (it minimises their pooled GED@1) and
the curve is flat from 0.02 to 0.5 — a broad optimum, not a fitted point, which
is the only reason one number picked on two projects is worth trusting on six.

It is a tilt and not a filter deliberately: agreement is 0.92–0.98, not 1.00,
and ergodic-theory has 16 true `theorem → def` edges that a hard constraint
would discard permanently.

**Attribution, stated plainly: running the same configuration at `alpha = 0` —
PPR contributing nothing — gives byte-identical GED.** The gain is entirely the
assignment. PPR still adds zero in the reordering regime, exactly as everywhere
else in this README.

Why it works: the cosine top-k is chosen one statement at a time, so twenty
statements may all claim the same conspicuous declaration. A blueprint is not
like that — a declaration already spoken for by a better-matching statement is
evidence *against* this one. Assignment is also the first anchor ordering here
that is **not** a function of any single row's cosine, which is what everything
else in the pipeline failed to be.

One trap, and it is the whole design: between rounds a taken column must be
barred **to that statement only**, not removed from the pool. Global removal
lets a wrong round-1 claim steal a declaration permanently and recall
*saturates* — pfr sticks at 0.750 from k=5 while the cosine reaches 0.931. The
gain comes from competition, not exclusivity.

### Hungarian seeds do rescue small-N expansion, but only where recall is broken

At a fixed budget of 15, `k=5` Hungarian anchors plus 10 PPR-expanded candidates
against the alternatives:

| project | cos@15 | hung@15 | H5 + 10 PPR |
|---|---|---|---|
| equational-theories | 0.370 | 0.370 | **0.395** |
| sphere-eversion | 0.877 | 0.877 | **0.901** |
| ergodic-theory | 0.958 | 0.958 | **0.961** |
| pfr | 0.931 | **0.940** | 0.931 |
| brownian-motion | **0.993** | 0.993 | 0.986 |
| ~~localic-caratheodory~~ *(bad data)* | 0.833 | 0.833 | 0.767 |
| carleson | 0.782 | **0.786** | 0.710 |

Cosine-anchored 5/5 won 0 of 7; Hungarian-anchored 5+10 wins 3 of 7. Better
seeds genuinely lower the expansion floor -- from ~23 candidates to 15 -- but
only on the three projects that had recall headroom to begin with. Elsewhere the
budget is better spent entirely on Hungarian anchors, and carleson is hurt
badly (-0.072), as at every other expansion setting.

Widening the anchors does not help either. Hungarian `10 + 10` at budget 20 wins
only on sphere-eversion; `hung@20` ties or beats every split tried and wins
outright on pfr (0.956 vs 0.944):

| split | budget | wins of 7 |
|---|---|---|
| cosine 10 + 10 | 20 | 1 |
| Hungarian 5 + 10 | 15 | 3 |
| Hungarian 10 + 10 | 20 | 1 |

`5 + 10` scores better not because it is a better configuration but because
**the cosine control strengthens faster with budget than the expansion does**:
on equational-theories the cosine goes 0.370@15 to 0.407@20 while the expanded
set goes 0.395 to 0.401. The embedding's ranks 16-20 are worth more than the
graph's marginal candidates, so every extra unit of budget favours the baseline.

The operating rule: **at any budget up to 20, spend it all on Hungarian anchors.
Add PPR expansion only above ~30 candidates, and only where baseline recall@k is
low.**

## Multi-assignment

11.5% of statements have more than one declaration, but those carry 15.6% of all
true edges, so one-prediction-per-statement caps recall at 0.844. Two methods
were built (`ppr/assign.py`); the post-hoc one wins:

| pooled, 5 projects | F2 | precision | recall | GED@1 |
|---|---|---|---|---|
| assignment alone (1 per statement) | 0.7102 | 0.816 | 0.688 | **715** |
| `local_expand` (module + window) | **0.7400** | 0.755 | 0.736 | 769 |
| `ppr_expand` (diffusion) | 0.7405 | 0.622 | 0.778 | 1063 |
| `mass_expand` (mass-scaled tolerance) | 0.7299 | 0.549 | **0.795** | 1311 |

Per truth-set size, which is how these should be read — pooled hides that this
is 75% one problem and 25% another:

| bucket | assignment | `local_expand` | `ppr_expand` | `mass_expand` |
|---|---|---|---|---|
| size 1 (75% of edges) | 0.8196 | **0.8308** | 0.8198 | 0.7956 |
| size 2 | 0.4658 | 0.5920 | 0.6092 | **0.6491** |
| size ≥3 (36% of misses) | 0.2050 | 0.2612 | 0.3025 | **0.3228** |
| recall, all | 0.688 | 0.736 | 0.778 | **0.795** |

All three keep the assignment and add to it, thresholded *relative to each
statement's own top score* — which is what makes them transfer across projects,
where an absolute threshold does not. `local_expand` improves **all five
projects**, the largest gain on held-out carleson (+0.055).

End to end, all local and no LLM — cosine → kind prior → Hungarian →
local expansion — F2 goes **0.6758 → 0.7400 (+9.5% relative)**.

**Note the direction of GED.** F2 weights recall 4:1; GED weights a false
positive exactly like a false negative. Every method that widens a set moves the
two apart, so **if GED is the objective, predict one declaration per statement
and stop** — the multi-assignment work applies only under F2.

## Secondary result

**PPR works — as a candidate generator, not as a reranker.** Asked to reorder a
top-20, it does nothing (and no edge feature, normalisation or reranker changes
that). Asked to *expand* the candidate set, it beats the embedding at the same
budget on every project whose retrieval is not already saturated, by up to 15
recall points.

The two regimes, and why the distinction was easy to miss:

| project | cosine R@20 | PPR recall @80 | cosine @80 | delta |
|---|---|---|---|---|
| equational-theories | 0.407 | **0.556** | 0.494 | **+0.062** |
| carleson (held out) | 0.794 | 0.895 | 0.891 | +0.004 |
| ~~localic-caratheodory~~ *(bad data)* | 0.833 | 0.967 | 0.933 | +0.033 |
| sphere-eversion | 0.877 | **1.000** | 0.926 | **+0.074** |
| pfr | 0.944 | 1.000 | 0.980 | +0.020 |
| ergodic-theory | 0.964 | — | — | nothing left to find |
| brownian-motion | 0.996 | — | — | nothing left to find |

"@80" is the union of the cosine top-20 and the PPR top-80, scored against the
cosine's own top-*n* at the **same total candidate count** — so this is not the
free lunch of simply looking at more declarations. On equational-theories the
gain grows with budget: +0.062 at 80, +0.117 at 180, **+0.154 at 480** (0.747
against 0.593).

The dev pair is at 0.964 and 0.996 recall@20. **Every null result in this
README was measured on the two projects where PPR has nothing to contribute.**
That is a lesson about choosing dev sets by task headroom, not by convenience.

### There is a floor: expansion does not pay below ~30 candidates

Splitting a small budget between the retriever and the graph is a losing trade.
At `k = 10` anchors plus 10 expanded (budget 20, against the cosine's top-20):

| project | anchors-only R@10 | k=10 +10 | cosine@20 | delta |
|---|---|---|---|---|
| sphere-eversion | 0.827 | 0.901 | 0.877 | **+0.025** |
| equational-theories | 0.370 | 0.407 | 0.407 | 0.000 |
| pfr | 0.923 | 0.944 | 0.944 | 0.000 |
| ~~localic-caratheodory~~ *(bad data)* | 0.767 | 0.833 | 0.833 | 0.000 |
| ergodic-theory | 0.948 | 0.962 | 0.964 | −0.001 |
| brownian-motion | 0.967 | 0.982 | 0.996 | −0.014 |
| carleson | 0.723 | 0.744 | 0.794 | **−0.050** |

The graph cannot substitute for the retriever's *head*: with only 10 anchors the
embedding's own ranks 11–20 beat the graph's ten best new nodes nearly
everywhere.

But 10 anchors is too few, not 20 too many. **An even split at `k = 15` is the
best operating point found**, and it beats spending 20 on anchors at the same
budget of 30:

| project | k=15 +15 | cosine@30 | delta | (k=20 +10) |
|---|---|---|---|---|
| equational-theories | 0.457 | 0.414 | **+0.043** | +0.025 |
| sphere-eversion | 0.938 | 0.901 | **+0.037** | +0.012 |
| ergodic-theory | 0.971 | 0.966 | +0.004 | — |
| pfr | 0.952 | 0.956 | −0.004 | — |
| brownian-motion | 0.996 | 1.000 | −0.004 | — |
| carleson | 0.815 | 0.828 | −0.013 | — |
| ~~localic-caratheodory~~ *(bad data)* | 0.867 | 0.900 | −0.033 | — |

Gating the expansion on retriever confidence then buys the same gain for less.
`+15 to the least-confident half`: equational-theories +0.037 at mean budget
**23.6**, sphere-eversion +0.037 at **23.1**, and carleson +0.004 — the only
setting at which carleson is not negative.

So the floor is around **23 candidates on average, at k=15 with gated
expansion** — not the ~30 an all-anchors-first reading suggests. `--expand
[--top-k K] [--extra N ...]` reports the whole curve against the equal-cost
cosine; `confidence_gate` is the label-free top1-minus-top2 margin.

localic-caratheodory is struck through above and excluded from every pooled
figure: 30 annotated statements means one edge is ±0.033, and it was the only
project where post-hoc expansion regressed. Its rows are kept, struck, so the
record shows what was actually run.

The trend in `k` at a 50/50 split is monotone, and it bottoms out hard:

| k (budget 2k) | wins of 7 | best delta | worst delta |
|---|---|---|---|
| 5 | **0** | 0.000 | -0.036 |
| 10 | 1 | +0.025 | -0.050 |
| 15 | 3 | +0.043 | -0.033 |

k=5 loses on every project. There is a **minimum viable anchor count of about
15**: expansion appears to work by consensus -- the nodes worth adding are the
ones many anchors agree on -- and with five seeds there is no consensus to
measure, only five topic-generic neighbourhoods. (That mechanism is inferred
from the trend, not measured; the direct test is whether correctly-added nodes
are adjacent to more anchors than wrongly-added ones.)

So there is no small-N version of this. Under ~30 total candidates the graph is
a worse use of budget than more embedding hits; if the candidate set must be
under 20, spend all of it on the retriever.

And carleson never wins at any budget, so this is not purely a function of
baseline recall — it is a property of whether a project's missing declarations
are graph-reachable from its found ones.

### PPR on top of the best pipeline: inert, or harmful. Nothing between.

Run with the best anchors and the best base score (Hungarian + kind prior), and
fused scale-free by reciprocal-rank fusion so no weight-calibration excuse
survives — pooled GED@1 over six projects:

| seeds | w=0 | w=0.25 | w=0.5 | w=1.0 | w=2.0 |
|---|---|---|---|---|---|
| `rr` (anchor-rank weighted) | 755 | 755 | 755 | 755 | 755 |
| `uniform` | 755 | 1107 | 1453 | 1781 | 2091 |

With `rr` seeds the walk's ordering among the anchors **is** the seed ordering,
so fusing it with the anchor ranking fuses a ranking with itself: flat at every
weight, on every project, to the digit. Give the graph an independent voice with
uniform seeds and every increment of `w` makes it monotonically worse.

Two earlier readings of this were artefacts of the base score and are worth
recording so nobody re-derives them: `1/(1+pos)` with a tail of zeros makes the
top anchor an extreme z-score outlier, so `z(base) + alpha*z(-ppr_rank)` cannot
flip rank 1 at any alpha even though the two orderings correlate only at
Spearman 0.61–0.69. RRF removes that objection and the conclusion does not move.

**PPR contributes nothing to ranking. Its only demonstrated value is candidate
expansion (below), on recall-starved projects, above ~30 candidates.**

### The reordering regime, and why it is dead

At the slide's `alpha` every one of the six features is exactly inert, for a
structural reason: with `1/rank` seeds **the seed vector is the cosine
ranking**, so the walk re-reports the retriever — PPR rank correlates 0.71–0.83
with cosine rank, and for the `embedding` and `ALL` graphs the walk's top anchor
differs from the cosine's on 0 of 599 statements. A fusion term computed from a
monotone function of the cosine cannot reorder anything.

Seed uniformly (`--seed uniform`) and the graph finally disagrees, but badly:
every feature loses 14–294 GED at `alpha >= 0.05`. Every graph buildable from
the formal side measures *topic*, and every candidate in a top-20 is already on
topic. A hosted cross-encoder does not rescue it either — the Vertex reranker's
apparent win was `\label` leakage and reversed when labels were stripped
(scrapped).

## Running it

```bash
python -m ppr.evaluate                       # dev pair, default config
python -m ppr.evaluate --projects carleson   # held out. once.
python -m ppr.evaluate --ablate              # each edge feature alone
python -m ppr.evaluate --sweep               # features x fusion weight
python -m ppr.evaluate --seed uniform        # let the graph disagree with the cosine
python -m ppr.evaluate --feature overlap=1 embedding=2
python -m ppr.evaluate --truth formalizes    # answer key from FORMALIZES edges
python -m ppr.tests                          # 82 self-checks, no data needed
python -m ppr.order                          # refresh the uid cache
```

First run per project queries Neo4j for uids and streams the project's kg JSON
for dependencies (~40 s on ergodic-theory); both cache to `ppr/cache/`.

## Where the data comes from

| what | source | why |
|---|---|---|
| `cos`, `truth` | `export/<project>.npz` | already built by `lean-finder/export_matrices.py` |
| declaration uid + source position | Neo4j `LeanDeclaration.uid` | `fl:<module>::decl-000042`; the trailing number is the ordering |
| dependency references | `projects/<dir>/kg/**/*.json` | Neo4j merges and truncates them; the JSON keeps `dependency_refs` and `proof_dependency_refs` apart |

Column *c* of the matrix must be declaration *c*. `ppr/order.py` re-runs
`kg_corpus.py`'s exact query and **refuses to cache** unless every name and
module matches the matrix file — a silent misalignment would not crash, it would
just wire each declaration to a stranger's neighbours.

Gaps in the position numbers are expected: generated declarations are filtered
out of the corpus but keep their positions, so only ~65% of adjacent kept pairs
differ by 1 (median 1, p90 3–4, max ~40). Adjacency is therefore over *retained*
columns. `--max-gap` and `--gap-decay` exist for the opposite view; neither is
on by default, because the holes are mostly a theorem's own `._simp_*` lemmas.

## Metrics

Both blueprints are bipartite graphs on identified node sets, so a prediction is
an edge set:

- **precision** `TP/|E_pred|`, **recall** `TP/|E_true|`, **F2** `5PR/(4P+R)`
- **GED** — since the node correspondence is *given* by the uids rather than
  searched for, graph edit distance collapses to the exact symmetric difference:
  no node insertions or deletions are possible and no relabelling is free, so
  every edit is one edge insertion or deletion and `GED = FP + FN`. Reported raw
  and as `ged_norm = GED/|E_true|`.

Micro-averaged. Statements with no answer key are excluded — their true edge set
is unknown, not empty.

## Results

Default config, `truth=lean`. `+ppr` is the full pipeline; `cosine` is the
embedding alone.

| | @1 | @2 | @5 | @10 | @20 |
|---|---|---|---|---|---|
| **pooled dev** (852 statements, 962 true edges) | | | | | |
| cosine precision | 0.8404 | 0.4853 | 0.2106 | 0.1076 | 0.0549 |
| cosine recall | 0.7443 | 0.8597 | 0.9324 | 0.9532 | 0.9730 |
| cosine F2 | 0.7617 | 0.7448 | 0.5532 | 0.3707 | 0.2241 |
| cosine GED | 382 | 1012 | 3428 | 7648 | 16130 |
| +ppr F2 | 0.7617 | 0.7448 | 0.5532 | 0.3707 | 0.2241 |
| +ppr GED | 382 | 1012 | 3428 | 7648 | 16130 |
| **carleson** (held out, 170 statements, 238 edges) | | | | | |
| cosine F2 | 0.4679 | 0.5186 | 0.4467 | 0.3243 | 0.2171 |
| cosine GED | 198 | 310 | 766 | 1594 | 3260 |
| +ppr F2 | 0.4679 | 0.5186 | 0.4467 | 0.3243 | 0.2171 |
| +ppr GED | 198 | 310 | 766 | 1594 | 3260 |

With source-order edges only (`--feature proximity`), PPR moves the pooled dev
GED@2 from 1012 to 1010 — 2 edges out of 962. That is the entire effect.

Adding the Vertex reranker as steps (c) and (f), GED@1 / F2@1 per project — note
the two dev sets disagree in *sign*, which the leakage section below explains:

| | ergodic GED@1 | ergodic F2@1 | brownian GED@1 | brownian F2@1 |
|---|---|---|---|---|
| cosine | 243 | 0.7772 | 139 | 0.7237 |
| +ppr | 243 | 0.7772 | 139 | 0.7237 |
| +rerank | 219 | 0.7951 | 185 | 0.6392 |
| +rerank+ppr | 219 | 0.7951 | 185 | 0.6392 |

`+rerank+ppr` equals `+rerank` to four decimals on both sets: even with seeds the
walk cannot reorder, the graph still has nothing to add.

F2 peaks at `@1` on the dev pair and at `@2` on carleson; GED is minimised at
`@1` everywhere. Predicting one declaration per statement is the operating
point, which matches a mean true edge count of about 1.1.

## Why the graph does not help

Three separate findings, each measured on the dev pair only.

**1. The Laplacian reranker (step c) is actively harmful — dropped.** hit@1 is
monotone decreasing in the smoothing strength on both dev sets, reaching the
baseline only as `lam -> 0` (0.872 → 0.839 → 0.768 → 0.679 → 0.568 for
`lam = 0, 0.1, 0.25, 0.5, 1.0` on ergodic-theory). Consecutive declarations
share a *topic*, but exactly one of them formalises the statement and its
neighbours are guaranteed wrong answers, so averaging along the chain moves
score off the single right node. A graph prior helps where the target is a
*region*; here it is a point. `ppr/smooth.py` keeps the code and the table;
`S_rerank` is now the raw cosine.

Half of the original damage was a *bug*, worth recording separately: with
`D^{-1/2} A D^{-1/2}`, row sums run 0 / 1 / 1.414 for isolated / interior /
endpoint nodes, so against a mostly-constant cosine row the smoothing partly
reranked declarations by *where in their file they sat*. The random-walk form
`D^{-1} A` (with self-loops on isolated nodes) preserves constants exactly and
recovers most of the gap — while still losing to doing nothing.

**2. Source-order adjacency carries real but far too weak signal.** Among
statements where the cosine top-1 is wrong but a true declaration is in the
top-20, the true one is a source-order neighbour of the cosine top-1 in 14/75
(ergodic) and 23/59 (brownian) cases. As a predictor that is 11%/21% precision
against a 5% base rate — a 2–4× lift, genuine, but it means 4 in 5 promoted
neighbours are wrong. Any `alpha` large enough to act on it does more harm than
good, and the harm/benefit balance flips sign between the two dev sets.

**3. PPR mostly re-reports its own seeds.** Seed mass dominates its own node, so
the PPR ranking nearly reproduces the anchor ranking, and the fusion term
carries little information beyond the cosine rank it was meant to complement.
PPR ranks a true node above the cosine top-1 in only 5/75 and 4/59 of the
fixable cases (and 0/75 once dependency edges are added).

**And the fusion weight cannot act anyway.** `alpha = 0.005` against a z-score
bounded near ±2 is a ±0.01 nudge, while the cosine gap between rank 1 and rank 2
has median 0.039 (ergodic) and 0.024 (brownian). The fusion term is arithmetically
incapable of flipping the top-1 on 83%/72% of statements. The slide's `alpha` is
calibrated for a reranker on a different scale — a cross-encoder logit, not a
cosine in [0,1]. Raising it to 0.02–0.05 was tried: ±4 edges, opposite signs on
the two dev sets. Noise.

**Shared-dependency edges do not change this.** At the default (`min_shared=2`,
`top_m=10`, weight = shared count) each declaration gains ~19 neighbours sharing
a median of ~36 references. That overlap is dominated by ubiquitous Mathlib
lemmas, so it measures "both are measure-theory proofs" rather than "both
formalise this statement" — a topic graph at far coarser resolution than the
task needs. Discounting common references (`--dep-metric idf`) and normalising
by union size (`--dep-metric jaccard`) were both tried and change nothing.

## The reranker, measured

Vertex AI Ranking (`semantic-ranker-default@latest`) runs the dev pair in ~20 s
for about $1, on the repo's existing ADC — no gcloud binary, no GPU. Two things
dominate the result, and neither is the model:

**Record formatting.** The declaration *name* must be in the record `content`,
not only in `title`. On 150 ergodic statements: name+doc+type 133/150 top-1,
type+doc with the name in `title` alone 125/150, cosine 126/150.

**Label leakage.** `export_matrices.py` records that `\label{}` matches the
declaration name on 0.726 of ergodic statements and 0.000 of brownian ones. The
reranker's gains track that exactly — top-1 hits on 200 statements:

| | ergodic | brownian |
|---|---|---|
| LeanFinder cosine | 166 | 153 |
| Vertex rerank, `\label` kept | 178 | 141 |
| Vertex rerank, `\label` stripped | 146 | 82 |

Strip the labels and it collapses. The bi-encoder degrades gracefully without
them; the generic reranker has no domain prior and falls back on the lexical
shortcut. Its ergodic win was string matching, not mathematics.

## What would be worth trying next

The headroom is real and narrow: recall@20 is 0.97 pooled on dev, so the true
declaration is nearly always *in* the candidate set and the whole problem is
ordering the top ~20 — discriminating *within* a run of topically identical
declarations. No formal-side graph can do that, and a general-purpose reranker
does not.

What would: a cross-encoder **fine-tuned on this pairing**, with the leakage test
above as its acceptance criterion — it has to beat the cosine with `\label`
stripped. Or a signal from outside the formal side entirely, such as proof text
or the commit that introduced the declaration alongside the statement.

## Layout

| file | |
|---|---|
| `order.py` | column → uid → source position, checked against the matrix, cached |
| `graph.py` | graph construction, transition matrix, normalisations |
| `deps.py` | shared-dependency edges from the project kg JSON |
| `features.py` | the six edge features, capped and scaled |
| `search.py` | anchors, seeds, PPR, merge, fusion, candidate expansion |
| `hungarian.py` | anchors by global assignment — the top-1 win |
| `prior.py` | the kind-agreement prior on the score matrix |
| `assign.py` | `local_expand` / `ppr_expand` / `mass_expand`, and set metrics |
| `evaluate.py` | precision / recall / F2 / GED against the answer key |
| `tests.py` | 82 synthetic self-checks; no Neo4j, no matrices, no network |

Scrapped after measurement, and recorded in
`claude/ppr-blueprint-reconstruction.md` rather than in code: Laplacian
smoothing (lost to the raw cosine at every strength), the Vertex AI reranker
(its only gain was `\label` leakage), and `semi_match` (flipped-capacity
multi-assignment — needed a per-project threshold that would not transfer).

Timing: ~1 ms/query end to end (the slide quotes 0.155 s), graph build excluded
and cached.
