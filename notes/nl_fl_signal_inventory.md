# NL-FL FORMALIZES signal inventory

Context: predicting/reconstructing FORMALIZES edges between NL (LaTeX blueprint)
nodes and FL (Lean declaration) nodes across 6 projects (brownian-motion,
carleson, ergodic-theory, flt, pfr, sphere-eversion). This document catalogs
every statistical indicator investigated, grouped by exactly what question
each one is evidence for. Where multiple formulas/variants were tested for the
same underlying question, only the empirically-best one is listed as a live
signal; inferior variants are noted in a "ruled out" aside rather than given
their own entry.

---

## A. Pairwise NL<->FL match-quality signals

Target question: **is this specific (NL statement `i`, Lean declaration `j`)
pair a true FORMALIZES edge?**

### `cos`
- **Definition**: Cosine similarity between the lean-finder embedding of NL
  node `i`'s LaTeX text and Lean declaration `j`.
- **Indicates**: Direct semantic similarity between one NL statement and one
  Lean declaration -- the base match-quality signal.
- **Verdict**: Strongest single signal for both (a) picking the right FL
  among candidates for a row, and (b) deciding whether the row has any real
  match at all (abstention).

### `rr_product`
- **Definition**: `rr_forward * rr_reverse`, where `rr_forward = 1/rank(j)`
  (ranking FL declarations by `cos` within NL row `i` only) and
  `rr_reverse = 1/rank(i)` (ranking NL nodes by `cos` within FL column `j`
  only). Equivalently `1 / (rank_forward * rank_reverse)` -- a strictly
  monotonic decreasing transform of the raw rank product, so any order-based
  statistic (Hits@K, MRR, AUC, percentile rank) computed from one is
  identical to the same statistic computed from the other.
- **Indicates**: Mutual/bidirectional-nearest-neighbor confidence that `j` is
  a *distinctive* true match for `i`, correcting for embedding "hub"
  declarations that superficially rank near the top for many unrelated
  queries.
- **Verdict**: Modest, consistent improvement over `cos` alone for picking
  the correct FL among already-relevant candidates (ranking task: pooled
  hits@1 0.7887 vs cos's 0.7797, improves in 5/6 projects individually).
  Strictly **worse than `cos` for abstention, in every one of the 6
  projects** (pooled AUC 0.8065 vs cos's 0.8671) -- purely rank-derived
  scores discard the absolute-magnitude information `cos` carries.
- **Ruled out as standalone signals**: `rr_forward` alone is redundant with
  `cos` -- bit-for-bit identical ranking in every project (it's a strictly
  monotonic transform of `cos` within a row), and completely uninformative
  for abstention (row-max is *always exactly 1.0* by construction -> AUC
  exactly 0.5000 in every project). `rr_reverse` alone is dominated by `cos`
  on both ranking and abstention, in every project.

### `jaccard_text`
- **Definition**: `|tokens(i) ∩ tokens(j)| / |tokens(i) ∪ tokens(j)|` --
  BPE tokens (lean-finder's own tokenizer) of NL LaTeX vs Lean `typeFull`
  pretty-print text, with LaTeX scaffolding and a domain-aware stopword list
  stripped first.
- **Indicates**: Symmetric lexical/vocabulary overlap between the NL
  statement and the Lean type.
- **Verdict**: Weak standalone (best of the three token-containment formulas
  tested, but still far behind `cos`: pooled hits@1 0.0695 vs cos's 0.7797).
- **Ruled out**: `c_fwd` (`|tokens(i)∩tokens(j)|/|tokens(i)|`) and `c_rev`
  (same numerator over `|tokens(j)|`) were both tested and are inferior to
  `jaccard_text` on both ranking and abstention.

### GBM combined score
- **Definition**: `HistGradientBoostingClassifier` trained on
  `cos, rr_forward, rr_reverse, rr_product, c_fwd, c_rev, jaccard_text` plus
  one-hot `nl_kind`/`lean_kind` categorical dummies.
- **Indicates**: A learned combination of all of the above signals.
- **Verdict**: Roughly ties `rr_product`/`cos` on ranking (pooled hits@1
  0.7950, mrr 0.8625); is the single best-performing signal tested for
  abstention (pooled AUC 0.9012).

### `nl_kind` x `lean_kind` pairing (non-naive)
- **Definition**: NOT literal string equality -- Lean has no `lemma`/
  `corollary`/`proposition` declaration kind at all; everything claim-like is
  kind `theorem`. The real, verified structure: `definition`-type NL
  statements pair overwhelmingly with Lean `def`/`inductive` kinds (94.8%
  combined, lift 4.6x/5.8x); every claim-type NL kind (`theorem`/`lemma`/
  `corollary`/`proposition`) pairs overwhelmingly with Lean `theorem` (94-97%,
  lift ~1.2x).
- **Indicates**: Which broad Lean-declaration category (definition-like vs
  theorem-like) is plausible for a given NL statement's kind.
- **Verdict**: Genuinely strong (chi2=1247.6, p~5e-264), but only as a
  **binary** split -- no reliable finer distinction was found among the
  claim-type kinds themselves (tested: chi2=8.13, p=0.043, doesn't replicate
  per-project, driven by one project's noise -- not usable).

---

## B. FL-FL sibling-relationship signal

Target question: **do two DIFFERENT Lean declarations `j1`, `j2` formalize
the SAME NL node?** (used as a bonus term for co-assigning declarations to one
NL statement)

### `dep_cosine(dependency_refs)`
- **Definition**: `|S_A ∩ S_B| / sqrt(|S_A| * |S_B|)`, where `S_A`, `S_B` are
  the two declarations' **statement-level** dependency sets (`dependency_refs`:
  types/declarations referenced in the declaration's *type signature*, NOT its
  proof body; sourced from the raw per-project extractor JSON
  `lean-projects/*/outputDir/*.json`, not Neo4j's `DEPENDS_ON` edges -- see
  reliability note below).
- **Indicates**: How much two Lean declarations' *stated* mathematical
  content overlaps -- evidence they are true siblings (both formalizing the
  same NL statement).
- **Verdict**: Winner of 15 tested combinations (5 metrics -- jaccard,
  overlap, dice, cosine, raw_count -- x 3 dependency-list variants --
  statement-only, proof-only, statement+proof union), restricted to metrics
  naturally bounded to [0,1]. AUC 0.794 against a same-module random-pair
  baseline, pooled across all 6 projects (n=495 true sibling pairs).
- **Ruled out**:
  - `raw_count(dependency_refs)` (unnormalized intersection size) scored
    marginally higher (AUC 0.822) but isn't bounded to [0,1]; not adopted
    since the energy-model pipeline percentile-normalizes every signal
    before combining anyway, and a naturally-bounded metric was preferred.
  - `combined_refs` (statement-level | proof-level union) was the **worst**
    dependency-list variant tested on every metric (e.g. jaccard AUC 0.711
    vs dependency_refs-alone's 0.784) -- proof-level dependencies are
    noisier (generic proof machinery/implementation tricks) and dilute the
    cleaner statement-level signal rather than reinforcing it. This was the
    originally-used variant; it has been replaced.
  - `proof_dependency_refs` alone: also worse than `dependency_refs` alone
    on every metric (e.g. jaccard AUC 0.725).
  - Mathlib-filtered (`_non_mathlib`) variants of every field: all slightly
    *worse* than their unfiltered counterparts (e.g. dependency_refs jaccard
    AUC 0.772 filtered vs 0.784 unfiltered) -- Mathlib dependencies still
    carry real topical signal, so filtering them out throws away
    information rather than reducing noise.
  - `overlap` (Szymkiewicz-Simpson, `|S_A∩S_B|/min(|S_A|,|S_B|)`) was the
    single worst-performing metric within every dependency-list variant --
    its min-size denominator over-rewards pairs where one side just has very
    few dependencies.

### Source/declaration-order proximity
- **Definition**: `1 / (1 + |order(j1) - order(j2)|)` if `j1`, `j2` are
  declared in the same Lean module (source file), else 0, where `order` is
  each declaration's sequential position within its module.
- **Indicates**: Physical closeness of two declarations within the same
  source file.
- **Verdict**: Verified real -- true sibling pairs sit much closer together
  in-file than random pairs (median gap 6 declarations vs 24 for random
  pairs).

**Reliability note on dependency lists**: `dependency_refs` and
`proof_dependency_refs` come from the raw per-project extractor JSON, which
retains every dependency target including unresolved Mathlib ones. Neo4j's
`DEPENDS_ON` edge type is a *separate, less reliable* derived source: the
light Lean-KG import merges statement- and proof-level refs into one edge
type indiscriminately, and its postprocessing step deletes every
`ExternalDeclaration` node that never resolved to a real project-local
`LeanDeclaration` -- which is *all* of Mathlib, since Mathlib itself was never
loaded as one of these project databases. So the live graph's dependency
edges have silently lost all Mathlib-dependency information. Nothing in this
document uses that Neo4j edge type; everything reads the raw JSON directly.

### `graph_ppr` (personalized PageRank over the dependency graph) -- FIXED, a real Mathlib-exclusion bug distinct from the DEPENDS_ON one above
- **Definition**: `scripts/lean/nl_fl_graph_ppr_feature.py` builds a
  within-project dependency graph from `combined_refs` (read from the raw
  JSON, per the reliability note above) and runs personalized PageRank
  seeded from the softmax of each NL row's full `cos` row, to get a
  "dependency-graph proximity to the embedding's own best guesses" score per
  (NL, lean) pair -- this is an **NL-FL pairwise** feature (section A's
  territory), not FL-FL sibling (section B), but is recorded here since this
  is where the Mathlib-dependency discussion already lives.
- **Bug found and fixed (this was not previously documented anywhere in this
  file at all -- an audit prompted by the section K Mathlib-resolution work
  found it missing entirely)**: the graph was built by turning each
  declaration's `combined_refs` into edges, but only if the target resolved
  to another column of that project's own `.npz` cosine matrix -- i.e. only
  to another entry in the *local, indexed* corpus. This is a **different**
  Mathlib-exclusion mechanism than the `DEPENDS_ON` one above (that one
  drops the data at the Neo4j-postprocessing step; this one had the correct,
  Mathlib-inclusive data already loaded from JSON, and threw the information
  away one step later, at graph-construction time). Concretely: if local
  declarations A and B both cite the same Mathlib lemma M, that shared
  citation is real signal that A and B are related -- but the pre-fix graph
  had no node for M, so A and B got zero connectivity through it, even
  though the JSON both of them were read from already recorded the shared
  reference.
- **Fix**: `build_graph` now adds one extra graph node per distinct
  dependency target that isn't already a `.npz` column (chiefly Mathlib
  declarations), with edges only *into* it from citing declarations (no
  fabricated outgoing edges -- Mathlib's own internal dependency graph isn't
  available here). PPR mass can now flow `A -> M -> B` the same way it
  already could through any shared local dependency. Only the original
  per-project lean-declaration columns are kept in the output `ppr` array;
  extra nodes are pure propagation scaffolding.
- **Effect of the fix, measured via `nl_fl_gbm_with_graph.py`** (adds
  `graph_ppr` to the existing 7-feature NL-FL GBM from section A): standalone
  `graph_ppr` PR-AUC 0.4748 (vs. `cos` alone at 0.4698, `rr_product` alone at
  0.6107 -- so on its own it's roughly cos-tier, not the strongest signal
  available, but genuinely informative). In the combined model, `graph_ppr`
  ranks as the **second-most-important feature by permutation importance**
  (0.0764, behind only `rr_product`'s 0.4501, ahead of `rr_forward` and
  `cos` themselves), and adds +0.0062 test PR-AUC over the 7-feature baseline
  (0.7210 -> 0.7272). Numbers from a single train/test split with no
  hyperparameter tuning (matching this whole file's existing "first read, not
  a tuned result" convention for GBM numbers) -- not re-measured against the
  pre-fix graph in this session (the bug was fixed, not benchmarked
  before/after), so the size of the *improvement specifically attributable
  to the fix* isn't isolated here, only the fixed feature's current value.
- **A structurally similar-looking but NOT-actually-buggy case, checked in
  the same pass**: `build_pairwise_dataset.py`'s `direct_dependency` feature
  (FL-FL, "does A directly cite B or B directly cite A") also only resolves
  a dependency target against the same project's own declaration set. This
  looked like the same bug at first glance, but isn't one: `direct_dependency`
  is a relationship between two declarations **both already known to be
  local** (both drawn from `keys`) -- Mathlib was never a candidate value for
  *either side* of that comparison to begin with, so there's no local-to-local
  edge being silently dropped by excluding it. `dependency_jaccard` (same
  file) is the feature that captures "A and B share a -- possibly Mathlib --
  dependency," and it already reads `combined_refs` unfiltered, confirmed
  correct. Recorded here so this doesn't get re-flagged as a third instance
  of the same bug on a future pass -- it was checked and is fine.

---

## C. Assignment-order-consistency signal

This is not a per-pair feature -- it is a property of a **whole candidate
assignment** (a full set of proposed NL-FL edges), used as a soft penalty
term in the energy-based solver.

### Intra-module order concordance
- **Definition**: For two *assigned* edges `(i1,j1)` and `(i2,j2)` whose FL
  declarations share a Lean module: count it as a violation if
  `sign(order(j1) - order(j2)) != sign(nl_line(i1) - nl_line(i2))`, where
  `order` is a declaration's sequential position within its module and
  `nl_line` is an NL environment's source line number.
- **Indicates**: Whether a candidate global assignment preserves the
  empirically-verified tendency for Lean declaration order within a module
  to track the NL blueprint document's paragraph/line order.
- **Verdict**: Verified strongly as a property of TRUE edges (pooled
  concordance 0.908 across 6913 comparable pairs; per-module Kendall tau
  median 0.949, n=208 modules). As a *penalty applied to a candidate
  assignment during search* (which may include wrong edges), it contributes
  only a small real lift over pure cosine (~+1 point F1 at a small weight);
  larger weights actively hurt, because the penalty judges pairs of
  *already-assigned* edges (some of which are wrong) against each other, and
  can end up swapping a correct-but-locally-discordant edge for an
  incorrect-but-order-consistent one -- the same failure mode as an earlier,
  fully-hard-constraint version of this idea, just softened.

---

## D. NL-node multiplicity signals

Target question: **GIVEN NL node `i` is formalized by at least one FL
declaration, how many FL declarations should be expected to formalize it?**

### NL statement length
- **Definition**: Character count (or word count -- both tested,
  essentially redundant) of NL node `i`'s raw LaTeX content.
- **Indicates**: Longer NL statements are more likely to be formalized by
  *multiple* Lean declarations.
- **Verdict**: Real, monotonic (mean length 345 -> 451 -> 620 characters
  across degree 1 / degree 2 / degree >=3 buckets, pooled). Directionally
  positive in 6/6 projects individually; statistically significant in 4/6
  (the 2 non-significant projects, flt and brownian-motion, simply have very
  few multiplicity examples to detect anything from -- 2 and 10 total -- not
  evidence the effect is absent there).

### Nested numbered sub-environment labels
- **Definition**: Count of `\label{}` LaTeX commands appearing inside a
  *nested* (i.e. not the NL statement's own outer) numbered `equation` or
  `enumerate` environment specifically -- explicitly excluding starred
  variants (`equation*`, `align*`), which cannot be individually
  cited/referenced.
- **Indicates**: A labeled sub-equation or labeled sub-condition signals a
  separable sub-claim, mildly raising the odds that the parent NL statement
  gets split across multiple Lean declarations.
- **Verdict**: Real but modest effect -- among matched NL nodes, having >=1
  such nested label roughly doubles the multiplicity rate (22% vs the 10%
  baseline rate among all matched nodes); the majority (78%) of nodes with a
  nested label are still plain 1-to-1 matches.
- **Ruled out / retracted**: see "Retracted findings" below -- the raw,
  undifferentiated nested-`\begin{}`-environment COUNT (counting every
  environment type, starred or not) is NOT a real signal on its own.

---

## E. NL-node existence signals

Target question: **is NL node `i` formalized by ANY FL declaration at all?**
(pooled base rate: 74.5%, restricted to already claim-like environment kinds)

### `nl_kind`
- **Definition**: The NL environment's category -- theorem / lemma /
  definition / corollary / proposition.
- **Indicates**: Base formalization rate varies strongly and reliably by
  kind.
- **Verdict**: Strong, real effect -- theorem 89.4%, proposition 95.7%,
  corollary 75.9%, lemma 71.6%, definition 65.5% formalized.

### NL statement length
- **Definition**: Same measure as in section D.
- **Indicates**: Longer NL statements are more likely to be formalized at
  all, not just formalized multiply.
- **Verdict**: Real (362 characters mean for formalized nodes vs 274 for
  non-formalized, p=4e-22, Mann-Whitney U).

---

## F. FL-node existence signals

Target question: **does Lean declaration `j` formalize ANY NL node at all?**
(pooled base rate: only 10.0% -- most declarations in a project are
infrastructure, not blueprint-cited claims)

### Auto-generated-name pattern
- **Definition**: Whether the declaration's fully-qualified name matches a
  known Lean auto-generated-suffix pattern (`.eq_1`, `.eq_2`, `.injEq`,
  `congr_simp`, `.rec`, `.recAux`, `.sizeOf_spec`, `.noConfusion`,
  `.casesOn`, etc. -- the standard suffixes Lean's elaborator attaches to
  compiler-generated auxiliary lemmas for structures/inductives).
- **Indicates**: Near-hard exclusion filter for candidate generation.
- **Verdict**: Very strong -- 0.0% of 1431 such declarations formalize
  anything, vs 10.9% of non-matching declarations (pooled base rate 10.0%).

### `lean_kind`
- **Definition**: The Lean declaration's kind -- def / theorem / inductive /
  ctor / axiom / opaque.
- **Indicates**: `ctor` (structure/inductive constructors) NEVER formalize
  anything; `inductive` (the type definition itself) formalizes surprisingly
  often; `def` and `theorem` sit close to the overall base rate.
- **Verdict**: Strong, categorical -- ctor 0.0% (n=169), inductive 26.7%,
  def 9.8%, theorem 10.0%, axiom/opaque 0.0% (tiny n, but conceptually
  expected).

### `typeFull` length
- **Definition**: Character length of the Lean declaration's pretty-printed
  type signature (the `typeFull` field).
- **Indicates**: Longer/more complex stated types are substantially more
  likely to correspond to a blueprint-cited claim.
- **Verdict**: Very strong (542 characters mean for formalized declarations
  vs 360 for non-formalized, p=3e-67, Mann-Whitney U, n=16710).

### Namespace depth
- **Definition**: Count of `.` characters in the declaration's
  fully-qualified name (i.e. how many namespace levels deep it sits).
- **Indicates**: Formalized declarations tend to sit shallower in the
  namespace (less deeply nested / more "prominent") than internal/auxiliary
  helper lemmas.
- **Verdict**: Real but modest (1.19 dots mean for formalized vs 1.37 for
  non-formalized, p=7e-12).

---

## Retracted / explicitly debunked findings

These looked plausible at first pass but did not survive a proper per-project
or robustness check. Listed explicitly so they are not mistakenly reused.

- **Nested `\begin{equation}` / `\begin{align}` presence as a general
  cross-project multiplicity signal.** RETRACTED. Of 121 total nested
  `equation` occurrences pooled across all 6 projects, 107 (88%) came from a
  single project (`carleson`); the signal is entirely absent in 4 of 6
  projects (brownian-motion, ergodic-theory, flt, sphere-eversion), and even
  in the one other project where it appears at all (`pfr`, n=14), the effect
  is completely flat (mean degree 1.21 present vs 1.21 absent). This is one
  project's blueprint-writing-style artifact, not a general phenomenon.
- **Blueprint citation in-degree** (how many *other* NL statements cite this
  one via `\uses{}`) as an NL-existence signal. Tested directly: not
  significant (Mann-Whitney U p=0.33). Being a heavily-relied-upon
  foundational lemma does NOT predict getting formalized.
- **Blueprint out-degree** (`\uses{}` count -- how many other things THIS
  statement cites) as an NL-existence signal. Technically p=0.011 but with a
  trivial effect size (1.02 mean for formalized vs 1.12 for non-formalized)
  in a counter-intuitive direction (more citing -> slightly LESS likely
  formalized); not practically useful.
- **Residual differentiation among claim-type `nl_kind`s** (corollary vs
  lemma vs proposition vs theorem, beyond the shared "mostly formalized as
  Lean `theorem`" pattern they all share). Marginal at best (chi2=8.13,
  dof=3, p=0.043) and does not replicate per-project -- driven almost
  entirely by one project (`flt`) showing an inconsistent, small-sample
  pattern (elevated def-rate for both `corollary` and `theorem` there, n=12
  and n=44 respectively) while every other project shows ~0% for those same
  cells.
- **`rr_forward` and `rr_reverse` as standalone pairwise-match signals.**
  Both dominated by `cos` -- see section A.

---

# Part 2: newly brainstormed signals

Everything below is new material from a follow-up brainstorming pass. Verified
items include concrete numbers from ad-hoc checks against the raw blueprint
`.tex` sources and the `lean-finder/data/*.jsonl` extractor dumps (all cross-
checked against the *true* `\lean{}` tags purely to measure whether the idea
holds -- exactly as sections A-F already do for other signals -- never as
part of a proposed production feature, since `\lean{}` itself is the edge
being reconstructed and stays off-limits as an input). Speculative items are
flagged as such and have not been checked at all; per the brief, they're
included anyway in case they're worth a real test.

**Standing methodological caveat, applying to every "verdict" below**: we do
not assume foreknowledge of which LaTeX environments will turn out to carry
a `\lean{}` tag (i.e. get formalized) at all -- that's precisely section E's
open question, not a given. Every test in this document (Part 1 and Part 2
alike) is necessarily evaluated on the subset of environments *already
confirmed* to have a true `\lean{}` edge, because that's the only way to
define "correct" for a ranking/match-quality metric in the first place --
this mirrors exactly how sections A/B validate `cos`, `rr_product`,
`dep_cosine`, etc. against known edges. But that means every "coverage",
"hit rate", "mean", etc. reported below is implicitly a statement of the
form *P(property | this environment is already known to be formalized)* --
**not** an unconditional statement about blueprint environments in general,
and **not** a claim that the signal helps decide *whether* an environment
is formalized at all (that would need a separate, differently-designed test
explicitly contrasting known-formalized vs. known-NOT-formalized
environments, which nothing in this document does). Where a number could
plausibly be misread as an unconditional population statistic, it's called
out explicitly.

## G. New pairwise match-quality signals (extends section A)

### `docstring_cos` / `docstring_jaccard` -- **CORRECTION: `docString` is not actually unused by `cos`; see below**
- **This entry's original framing was wrong and is kept, struck through in
  spirit, so the correction is traceable rather than silently rewriting
  history.** It claimed `docString` was "an entirely unused text channel"
  and that "every signal in section A that reads the Lean side's text
  (`cos`, `jaccard_text`, `c_fwd`, `c_rev`) is computed against `typeFull`."
  **Checked directly against `lean-finder`'s own code
  (`lean-finder/build_index.py:format_entry`) and this is false for `cos`
  specifically**: the actual Lean-side text `cos`'s embedding is built from
  is a formatted string concatenating **`name` + `kind` + `typeFull` +
  `docString` all together** --
  `"{'formal_name': ..., 'kind': ..., 'type': <typeFull>, 'docstring': <docString>}"`
  -- not `typeFull` alone. (The NL side, per `search.py:get_detailed_instruct`,
  is just the raw LaTeX statement wrapped in an instruction template, nothing
  concatenated in.) So `docString` was already inside what `cos` sees this
  whole time; only `jaccard_text`/`c_fwd`/`c_rev` (and the `typeFull`-length
  signal in section F) are genuinely `typeFull`-exclusive.
- **What's still a legitimate, narrower idea**: not "add `docString` to the
  embedding" (already true), but **isolating `docString` alone** -- a
  separate embedding/Jaccard computed from *only* `docString` text, with
  `name`/`kind`/`typeFull` excluded -- since it's currently the *last* field
  in a long concatenated string behind a potentially very long `typeFull`
  (some of these run well past a thousand characters), so it may be diluted
  in the pooled embedding regardless of the 8192-token max length not being
  hit outright. Also worth trying: a per-declaration categorical
  "has-docstring" flag as a GBM feature, since its presence/absence differs
  so much by project (see coverage numbers below) that it may carry
  information on its own, independent of what it says.
- **Coverage (checked, unchanged from before)**: `docString` is populated
  for only some declarations -- 17.0% (sphere-eversion), 22.2%
  (brownian-motion, carleson), 29.5% (flt), 50.2% (pfr), 82.7%
  (ergodic-theory).
- **Verdict**: Downgraded from "high-confidence-of-value, unused" to "a
  narrower dilution-correction idea, not yet tested" -- isolating
  `docString` alone and comparing its own `cos`-style score against the
  existing combined-field `cos` has not been run.

### `label_name_jaccard` -- blueprint `\label{}` slug vs. Lean declaration name
- **Definition**: Token-set Jaccard between the words in an NL environment's
  own LaTeX `\label{...}` slug (e.g. `first-estimate`, `tau-min-def`,
  camelCase/snake_case/kebab-case-normalized and split into word tokens) and
  the last dotted component of a candidate Lean declaration's fully-qualified
  name (e.g. `first_estimate`). This is deliberately **not** the `\lean{}`
  tag -- `\label{}` exists purely for the blueprint's own internal
  `\Cref{}`/`\eqref{}` cross-referencing and would exist even in a blueprint
  with no Lean formalization at all; it just happens that the same author
  often reuses similar short mnemonic phrasing for both the citation label
  and the eventual Lean identifier.
- **Indicates**: Same underlying idea as `jaccard_text`, but targeting the
  *identifier* naming convention specifically rather than full-body token
  overlap -- a different, narrower channel that should be roughly
  independent noise-wise from `jaccard_text`/`cos`.
- **Verdict (checked, via label immediately preceding a `\lean{}` tag, across
  all 6 projects)**: Real and substantially above chance, but with large
  per-project spread -- median Jaccard 1.0/0.708/0.583/0.333/0.2 and mean
  0.818/0.567/0.526/0.361/0.286 for ergodic-theory/carleson/brownian-motion/
  sphere-eversion/pfr respectively (FLT: mean 0.535, median 0.613); exact
  full-token match rate ranges from 0% (brownian-motion, sphere-eversion --
  these projects' labels tend to be full descriptive phrases rather than
  name-like slugs) up to 77.3% (ergodic-theory, whose blueprint labels are
  visibly written to mirror Lean identifiers almost 1:1). Worth adding as a
  genuine new column; likely needs a per-project or per-project-style
  calibration/weight rather than one global coefficient, given the spread.

### `title_name_jaccard` -- optional `\begin{theorem}[Title]` bracket vs. Lean name (weaker cousin)
- **Definition**: Same Jaccard construction as above, but against the free
  human-readable optional title some environments carry (e.g.
  `\begin{theorem}[Entropy version of PFR]`) instead of the `\label{}` slug.
- **Indicates**: Same idea, different source text -- titles are looser,
  more sentence-like paraphrases ("$\tau$ functional", "Constructing good
  variables, I") rather than name-shaped slugs.
- **Verdict (checked)**: Noticeably weaker and much more project-dependent
  than `label_name_jaccard` -- mean Jaccard 0.727 (carleson, where it's
  actually the *strongest* of all name-matching signals found, median
  exactly 1.0) but only 0.191/0.221/0.448 for pfr/ergodic-theory/
  brownian-motion, and unusable in sphere-eversion/FLT where almost no
  environments carry a bracketed title at all (n=6, n=3 total across the
  whole project). Only worth including as a secondary/fallback feature (used
  when present, weighted low, or folded into `label_name_jaccard` via
  max-of-both) rather than a signal in its own right.

### Rare numeric-literal co-occurrence -- TESTED, real but highly project-style-dependent
- **Idea**: Many blueprint statements carry distinctive numeric constants
  (e.g. PFR's `approx_hom_pfr` involves `2^144` and `K^122`; its
  `entropic_PFR_conjecture` involves `11` and `d[...] \le 6 ...`). These
  constants show up verbatim in the corresponding `typeFull`
  (`HPow.hPow 2 144`, `HPow.hPow K 122`, literal `11`). A feature counting
  shared *rare* numeric literals (excluding trivial/ubiquitous ones,
  and excluding NL-side subscript indices like the `1`/`2` in `X_1`, `X_2`)
  between an NL statement's raw LaTeX and a candidate declaration's
  `typeFull` could be a cheap, high-precision corroborating signal.
- **Verdict (tested, threshold: numeral value >= 10)**: Real where
  applicable, but **coverage is low and hit-rate is wildly
  project-dependent**. Methodological note applying to every number in this
  entry (see the standing caveat at the top of Part 2 -- this document does
  not assume we know in advance which environments will turn out to have a
  `\lean{}` tag; every statistic below is measured only over environments
  ALREADY confirmed to have one, i.e. it is conditional on formalization
  having happened, not a claim about blueprint environments in general):
  pooled across all 6 projects, only 8.5% of the *already-`\lean{}`-tagged*
  NL environments even contain a numeral this large at all; of those that do,
  the true Lean target shares it only 22.0% of the time pooled -- but that
  pooled number hides enormous spread: **pfr 79.2%** hit rate (matches the
  motivating example) vs. **carleson 9.7%, ergodic-theory 8.3%, flt 0.0%**.
  When it does hit, it's a strong restriction: on average only ~3 other
  declarations in the whole project (out of 1200-4700) share that numeral.
  Lowering the threshold to >=3 roughly doubles coverage (16.4%) and pooled
  hit-rate (47.7%) but the "hit" becomes far less discriminative (median 69
  other declarations now share it -- barely better than nothing project-wide).
- **Root cause of the low-hit-rate projects, diagnosed directly**: carleson,
  ergodic-theory and flt don't literalize their bound constants in the
  theorem statement at all -- they name them. E.g. carleson's blueprint
  states a bound of `2^{442a^3}`/`2^{117a^3}`/`2^{102a^3}` in several
  theorems, but every one of those theorems' `typeFull` (and, checked
  directly, even the **raw, unelaborated Lean source**) states the bound as
  an opaque named constant (`C_Ts a`, or in a related file `C2_0_3`) whose
  own *value* is defined once, elsewhere, and never inlined. So this isn't a
  pretty-printing artifact fixable by reading raw source instead of
  `typeFull` -- it's a genuine modeling-style difference between projects:
  PFR literalizes its bounds inline (making numeral-matching easy); carleson
  abstracts every bound behind a named constant (making numeral-matching
  fail by design). **Interesting side-discovery while diagnosing this**:
  carleson's named constants are themselves often numbered after the source
  paper's own theorem/equation numbering -- `C2_0_3` for the constant used
  in `antichain_operator`, whose file-header doc-comment literally reads
  `` `antichain_operator`: Proposition 2.0.3. `` -- so a *refined* version of
  this idea (matching paper-numbering embedded in constant/declaration names
  and file-header "main results" comments against numbered blueprint
  environments, rather than matching literal numeral values) might recover
  what the naive version misses in exactly the projects where it currently
  fails. Not tested -- flagging as the natural next iteration.

### Bare math-symbol/binder-name overlap -- TESTED, real and moderately strong
- **Idea**: A narrower cousin of `jaccard_text` that extracts only
  single-letter/subscripted symbol tokens (`$X_1$`, `$X_2$`, `$G$`, `$H$`,
  `$\Omega$`) from the NL LaTeX and single-letter Lean binder names from
  `typeFull`, ignoring every other token. The intuition is that a
  formalizer very often keeps the paper's own variable names as Lean binder
  names verbatim, which the existing full-vocabulary `jaccard_text` may
  dilute by mixing symbol tokens in with much more numerous ordinary English
  and Mathlib-jargon tokens.
- **Verdict (tested)**: Real and meaningfully above chance. Measured as an
  AUC against random same-project negative pairs (5 negatives sampled per
  true pair, same methodology as section B's `dep_cosine` check): **pooled
  AUC 0.666** (n=1063 true pairs, 5315 negatives), ranging from 0.570
  (brownian-motion) up to 0.785 (pfr) per project. Weaker than `cos` but a
  real, mostly-independent-feeling signal in the same tier as some of the
  section A/B signals already adopted.
- **Bonus finding while building this test -- matters more than the base
  result**: this was originally tested against `typeFull` (the fully
  elaborated, notation-stripped pretty-print). But several projects define
  `notation3`-based custom Lean notation that deliberately mirrors the
  blueprint's own LaTeX macros (verified directly in PFR:
  `notation3 "d[" X " # " Y "]" => rdist X Y`, `` notation3 "I[" X " : " Y "|" Z "]" `` ,
  matching the blueprint's own `d[X_1;X_2]`/`I[U:V|S]` macros almost
  character-for-character) -- and **`typeFull` is generated with that
  notation switched off** (it shows raw desugared terms like
  `HAdd.hAdd`/`rdist p.X₀₁ U`, never the pretty `d[...]`/`I[...]` the
  notation would produce). The *raw, as-written Lean source signature*
  (before the `:=`/`:= by`) still uses the custom notation as the author
  typed it, though, so re-running the same symbol-overlap test against raw
  source text instead of `typeFull` gives a **noticeably better score in
  exactly the projects that lean on custom notation heavily** -- pfr 0.840
  vs. 0.785, carleson 0.785 vs. 0.681 -- but is a **wash or worse** in
  projects that don't (flt 0.545 vs. 0.689, roughly flat in
  brownian-motion/sphere-eversion/ergodic-theory). Taking
  **`max(raw_source_jaccard, typeFull_jaccard)` per pair beats either
  alone in every single project without exception** (pooled AUC 0.705 vs.
  0.666/0.660 for typeFull-only/raw-only), so this combination -- not
  either input by itself -- is the actual recommended feature. This is a
  more general point too: **any future signal reading Lean-side text should
  consider computing it against both `typeFull` and the raw, pre-elaboration
  source text and taking the max**.
  **Correction, checked directly against `lean-finder`'s own indexing code
  (`build_index.py:format_entry`)**: this generalization applies cleanly to
  `jaccard_text`/`c_fwd`/`c_rev` and to the `typeFull`-length signal in
  section F, which really are `typeFull`-exclusive -- but **not** to `cos`
  (and therefore not to `rr_product`/the GBM, which both inherit from it).
  `cos`'s Lean-side embedding input is already a formatted string
  concatenating `name` + `kind` + `typeFull` + `docString` together, not
  `typeFull` alone -- so `cos` already partially has the "also read
  `docString`" upgrade section G proposes below, and the raw-source-max
  trick would need to be applied by re-embedding a modified concatenated
  string (swap in raw source for the `typeFull` slot, or append it as a
  fifth field), not by computing a second parallel score the way it works
  for the purely lexical `typeFull`-only signals.

## H. New sibling-relationship signal (extends section B)

### Same `section`/`namespace` scope as a discrete sibling feature -- TESTED, mostly doesn't pan out
- **Idea**: The existing `dep_cosine(dependency_refs)` and order-proximity
  signals in section B both operate at the whole-module (file) level. Both
  the blueprint (`\section{}`) and the Lean source (`namespace`/`section ...
  variable ...` blocks) additionally group declarations into finer scopes
  *within* a file/chapter. A simple boolean "declarations `j1`, `j2` sit in
  the same innermost Lean `section`/`namespace` block" could sharpen the
  existing same-module signal, the way `\section{}` boundaries visibly
  cluster blueprint theorems more tightly than "same chapter" alone (see the
  PFR `entropy_pfr.tex` excerpt read during this pass: distinct `\section{}`s
  for "Basic facts about minimizers" / "First estimate" / "Second estimate" /
  "Endgame" / "Conclusion", each a tight cluster of `\lean{}`-tagged
  environments).
- **Verdict (tested, via a purpose-built Lean `namespace`/`section` stack
  parser, on true sibling pairs -- two Lean names co-listed in one
  `\lean{a,b,...}` tag -- vs. a random-same-file baseline)**: **Mostly
  doesn't pan out, and the reason why is itself informative.** Pooled true
  sibling same-scope rate 33.0% vs. 28.1% for random same-file pairs (n=279
  true, n=837 random) -- real but a small lift, and it varies a lot per
  project (pfr: 47.2% vs. 40.9%; carleson: 18.5% vs. 15.0%; brownian-motion:
  100% vs. 96.1% -- i.e. essentially no discriminating power there at all).
  **Root cause, checked directly**: named Lean `section NAME ... end NAME` /
  `namespace NAME ... end NAME` blocks are rare relative to file count in
  every project (pfr: 49 named-scope declarations across 71 files; similar
  ~0.7-1.1-per-file ratios everywhere else) -- most files simply never open
  a second, finer-grained named scope at all, so for the large majority of
  declaration pairs this feature can only ever agree with (and is redundant
  with) the already-tested "same module" signal. It's real on the minority
  of files that *do* use an inner named `section` (confirmed one such case
  directly: PFR's `Endgame.lean` has a `section construct_good ... end
  construct_good` spanning exactly the block of lemmas the blueprint's
  "Constructing good variables, I/II" sub-cluster maps to) -- but too sparse
  across the corpus to be a broadly useful standalone feature. Not
  recommended as a priority addition; the existing same-module signal
  already captures nearly all of its value.

### Proof-length parity -- TESTED, real and one of the stronger new findings
- **Idea**: A sibling-relationship or even direct pairwise feature: the
  character/line length of an NL statement's `\begin{proof}...\end{proof}`
  body vs. the *tactic-block* length of a candidate Lean declaration's proof.
  Two declarations formalizing the same long, involved NL proof might both
  have unusually long Lean proofs; conversely a one-line `\begin{proof}
  Immediate from \Cref{...}.\end{proof}` (extremely common in PFR, per the
  `entropy_pfr.tex` excerpt) likely corresponds to a short, mostly
  `exact`/`simpa`-style Lean proof.
- **Definition used for the test**: NL proof length = character count of the
  `\begin{proof}...\end{proof}` body immediately following a `\lean{}`-tagged
  environment. Lean proof length = character count from the declaration's
  first `:=`/`:= by` token to the start of the next top-level declaration in
  the same file (a crude but cheap proxy -- doesn't attempt to isolate
  nested `have`/`calc` blocks or strip comments).
- **Verdict**: **Genuinely one of the stronger results from this whole
  pass.** Pooled Pearson r=0.303, Spearman rho=0.438 (n=1046 pairs across
  all 6 projects) between NL-proof-length and Lean-proof-length -- a real,
  monotonic relationship, not just noise. Strongest in pfr specifically
  (Pearson r=0.654, Spearman rho=0.564, n=176) where 1-line `\Cref{}`-only
  NL proofs cluster with short Lean proofs and the long inductive-argument
  NL proofs (e.g. the "Endgame" chapter excerpted earlier) cluster with
  long ones; weakest in sphere-eversion (r=0.028, n=33, likely just
  underpowered). Recommended as a genuine candidate feature for the D/E-style
  multiplicity and existence questions, and worth trying as a pairwise
  match-quality feature too (candidates with wildly mismatched proof-length
  percentiles are less likely to be the true match).
- **Coverage caveat, checked directly (this is not "every `\lean{}`-tagged
  environment has an adjacent proof")**: restricted to claim-kind
  environments (`definition`s obviously never have one, and were already
  excluded), coverage is 92-99.5% in pfr/brownian-motion/ergodic-theory/
  flt/sphere-eversion, but only **80.0% in carleson**. Checked why directly:
  several of carleson's headline theorems (`classical_carleson`,
  `metric_carleson`, `antichain_operator`, ...) have no `\begin{proof}` at
  all -- confirmed zero occurrences of the string in the raw source between
  consecutive labels -- because the blueprint proves them as corollaries of
  a further generalization stated later ("we prove Theorem
  `classical-carleson` as a corollary to a further generalization... Theorem
  [metric_carleson]"), i.e. the "proof" is the entire rest of the paper, not
  a discrete adjacent block. So the n=1046 pairs above implicitly **exclude
  headline/deferred-proof theorems** in favor of self-contained lemmas with
  an immediately-following proof -- a real selection effect, worth being
  explicit about rather than leaving implicit. Arguably benign for this
  particular signal though: a headline theorem's actual *Lean* proof is
  often a short final-assembly one-liner invoking many already-proved
  supporting lemmas regardless of how deep the underlying math is (seen
  directly with PFR's `entropic_PFR_conjecture` earlier in this document),
  so its raw proof-length wouldn't have tracked "how hard the NL statement
  is" in the way the signal intends anyway -- but this should stay a stated
  caveat, not a silently-baked-in assumption, and the same caveat would
  apply to any other pairwise feature computed only over proof-having
  environments.

## I. Blueprint-chapter <-> Lean-file locality signal (new category)

### `chapter_file_token_overlap`
- **Definition**: Blueprint sources for 5 of the 6 projects are split into
  one `.tex` file per topical chapter (e.g. PFR's `entropy_pfr.tex`,
  `fibring.tex`, `hom_pfr.tex`; brownian-motion's `brownian.tex`,
  `cadlag.tex`, `debut.tex`, `doob_meyer.tex`, `gaussian.tex`,
  `kolmogorov_chentsov.tex`). This feature checks whether any word-token of
  the containing chapter file's basename appears anywhere in the candidate
  Lean declaration's file path (e.g. `PFR/Endgame`, `PFR/Fibring`,
  `PFR/HomPFR`) -- a coarse candidate-restriction/boost feature usable
  before any embedding is even computed.
- **Indicates**: Blueprint chapter structure and Lean file/directory
  structure are usually authored by the same person around the same time
  and tend to mirror each other topically, independent of the `\lean{}`
  tagging mechanism.
- **Verdict (checked, via every `\lean{}`-tagged pair's containing chapter
  file vs. its true target's `path` field)**: Real but noisy and
  project-dependent -- match rate 82.5% (sphere-eversion), 69.2%
  (ergodic-theory), 47.2% (pfr), 34.6% (FLT), 26.6% (brownian-motion) --
  all well above what pure chance would give given each project has dozens
  of Lean files, but far from a hard rule. **Inapplicable to carleson**,
  whose entire blueprint lives in one undivided `chapter/main.tex` rather
  than per-topic files -- zero chapter-level file-name signal exists there
  at all (would need `\section{}`/`\subsection{}` title text against Lean
  file path instead, untested).

## J. Data-source gaps worth flagging

### `informal_name` / `informal_description` fields: present in schema, empty in practice
- The `lean-finder/data/*.jsonl` extractor schema includes `informal_name`
  and `informal_description` fields alongside `docString` -- but checked
  across all 6 projects, both are empty strings for **100% of declarations,
  every project**. Whatever upstream tooling can populate these (likely
  intended for some other project's doc-gen convention) never fired here.
  Noting this so a future pass doesn't re-discover the fields, get excited,
  and re-check only to find them empty again.

### Full git commit history (not available locally, but plausible)
- **Idea**: If a Lean declaration's file and an NL statement's blueprint
  chapter file were edited in the same commit, or within a short time window
  of each other, that's suggestive co-editing evidence for a match --
  completely independent of both the `\lean{}` tag and of any text-content
  signal already in use.
- **Checked and ruled out for now, not because the idea is bad but because
  the data isn't here**: every project under `lean-projects/*` is a bare
  extracted snapshot (`*-main`/`*-master` directory naming -- GitHub zip
  downloads), with **no `.git` directory of its own** in any of the 6
  projects (`git log` inside e.g. `pfr-master/` silently falls through to
  the *parent* `latex-kg` repo's own history, which is unrelated and would
  silently produce garbage if used naively). Getting real commit history
  would require actually cloning `github.com/teorth/pfr` etc. with full
  history rather than using the already-downloaded snapshot in this repo --
  a real option if network access is available, just not free.

## K. New NL-existence signals (extends section E)

Checked via `scripts/lean/nl_existence_new_signals_check.py`, which loads each
project's `<project>.npz` (the same file section A/G's `cos` checks use) and
reports AUC/Mann-Whitney U of each candidate value against a "formalized"
label, per project and pooled.

**Ground-truth label went through three passes before landing on the right
one -- worth recording all three, not just the last:**
1. Raw `len(nl_lean_refs[i]) > 0` (the `\lean{}` tag's mere presence,
   regardless of whether it resolves to anything): pooled 86.6% formalized.
2. `len(truth[i]) > 0` (the npz-**resolved** column, requiring the tag to
   match a column in *this project's own* FL declaration set): pooled 74.5%
   -- matches section E's previously-stated figure exactly, so this looked
   like the right fix at first.
3. **`truth[i]` OR the tag resolves to a real declaration in this project's
   own vendored Mathlib checkout** (`scripts/lean/
   resolve_formalizes_against_mathlib.py`, which builds an actual
   `namespace`/`def`/`theorem`/`lemma`-aware declaration index -- not
   substring search -- separately over each project's local Lean source and
   its `.lake/packages/mathlib`, since 4 distinct Mathlib revisions cover the
   6 projects): pooled 85.1%.

Pass 3 is the correct one, and it's much closer to pass 1 (raw tag) than to
pass 2 (`truth`) -- **most of the raw/`truth` gap was `truth` being wrong,
not the raw tag being wrong.** Mathlib is a legitimate formalization target
(a statement proved by citing an existing Mathlib lemma directly *is*
formalized), and `truth` was undercounting every such case purely because --
exactly as section B's "Reliability note on dependency lists" already
documents for the *dependency* graph -- Mathlib was never loaded as a
candidate column for any of these 6 project databases, so no Mathlib
declaration could ever resolve there regardless of how correct the tag was.
Once Mathlib citations are actually checked against the real, vendored
Mathlib source (not guessed from a handful of plausible-looking names -- an
earlier, since-discarded attempt at this same check overstated how much of
the gap was explained this way, in the other direction, from checking too few
examples by hand), pooled across the 6 projects: 205/1932 rows recovered via
a genuine Mathlib match, 0/1932 recovered via a genuine local-but-unindexed
declaration (a plain substring-search version of this check had suggested a
nonzero local-recovery count too, but a proper declaration-only extractor --
requiring an actual `def`/`theorem`/`lemma` keyword, not just the identifier
appearing somewhere in the file -- found that was entirely a false-positive
artifact of matching *uses* of Mathlib-provided names inside local files, not
real local declarations), and only 30/1932 pooled resolve nowhere at all
(presumably genuine typos/renames/aspirational tags -- `truth`'s "not
formalized" verdict is actually right about these). All numbers below use
this pass-3 label.

**Reliability caveat**: brownian-motion (n=170 negatives) and flt (n=94) are
the only two projects with a solidly-sized non-formalized class after this
correction; carleson (n=3), ergodic-theory (n=7), pfr (n=9), and
sphere-eversion (n=5) are thin enough that their individual AUCs should be
read as indicative, not conclusive.

**Side effect worth flagging explicitly**: crediting Mathlib-resolved rows
as "formalized" pulls some of the *best-cos*-based signals below down
relative to the `truth`-only pass, and this is structural, not noise -- `cos`
is computed only against this project's own local FL declarations, so a row
whose true formalization lives in Mathlib has no way to score well on `cos`
even though it genuinely is formalized. `cos`-based existence signals should
therefore be read as measuring "is this formalized *by a project-local
declaration*," a real but narrower question than plain "is this formalized
by anything, anywhere" -- the two coincide for most rows but diverge exactly
on the Mathlib-recovered ones.

### Strength-of-best-match via `cos` (row max)
- **Definition**: `max_j cos[i, j]` -- the same `cos` used in section A, but
  here read directly as a section-E-style existence signal (does *any*
  candidate look like a good enough match at all?) rather than a pairwise
  ranking signal, and measured over the full row (every FL declaration in the
  project), not a restricted top-k.
- **Verdict**: Still real, though weaker than the (methodologically wrong)
  `truth`-only pass suggested, for the structural reason above -- pooled AUC
  0.8177 (p=1.7e-66), positive in all 6 projects
  (0.738/0.723/0.954/0.846/0.795/0.701 for brownian-motion/carleson/
  ergodic-theory/flt/pfr/sphere-eversion). Complements section A's existing
  `cos` abstention AUC (0.8671, computed within that pipeline's own
  restricted candidate set and without ever needing to touch the
  Mathlib-recovery question) rather than duplicating it exactly.

### Strength-of-best-match via per-row `cos` z-score
- **Definition**: `(max_j cos[i,j] - mean_j cos[i,j]) / std_j cos[i,j]` --
  same idea, but normalizing the best candidate's score against the spread of
  *that row's own* candidate scores first, so a row where everything scores
  similarly (a flat, undiscriminating row) doesn't get credit just because
  its raw max happens to be high.
- **Verdict**: **Clearly worse than raw `cos`, and unstable in direction.**
  Pooled AUC 0.6392 -- well below raw `cos`'s 0.8177, and **reversed (worse
  than chance) in pfr** (0.294) and close to a coin flip in carleson (0.426),
  vs. positive in brownian-motion (0.775), ergodic-theory (0.756), flt
  (0.640), sphere-eversion (0.696). Not recommended in any form; per-row
  normalization is not a reliable improvement on raw `cos` under any of the
  three labeling passes tried.

### Punctuation count (`.`, `,`, `:`)
- **Definition**: Raw count of `.`/`,`/`:` characters anywhere in the NL
  environment's LaTeX body.
- **Verdict**: Weak, pooled AUC 0.5983 (p=8.2e-8), but **not consistently
  directional** under this label -- positive in brownian-motion (0.513),
  ergodic-theory (0.546), flt (0.629), sphere-eversion (0.586), essentially
  flat-to-slightly-reversed in carleson (0.496) and pfr (0.491). In the same
  weak, marginal tier as `jaccard_text`; not a priority addition.

### Combined `\label{}`/`\ref{}` count
- **Definition**: `text.count("\label{") + text.count("\ref{")` over the raw
  NL environment LaTeX; also tested with the environment's own opening
  `\label{}` subtracted out (`label_ref_extra`), to isolate labels/refs
  beyond the environment's self-identifying tag.
- **Verdict**: Weak and project-dependent. Pooled AUC 0.5548 for the raw
  count (p=2.4e-8) -- sphere-eversion shows perfect separation again (AUC
  1.0, but only n=5 negatives, so treat as indicative not conclusive), flt is
  genuinely positive (0.617, the best-powered project here), but pfr is
  **reversed** (0.376) and brownian-motion/ergodic-theory/carleson sit
  essentially at chance (0.481/0.519/0.515). Subtracting the environment's
  own label (`label_ref_extra`) collapses everything to within 0.02 of
  chance in 5/6 projects. Not a priority addition.

### Contained-environment length (count / total length / max length)
- **Definition**: Parses nested `\begin{X}...\end{X}` blocks inside the NL
  environment's body (outer `\begin{kind}[title]...\end{kind}` wrapper
  stripped first, any inner environment type counted -- equation, align,
  itemize, etc., not restricted to numbered/non-starred as section D's
  label-count signal was). Three variants tested: count of nested blocks,
  total character length summed across them, and max length among them.
- **Verdict**: **Null pooled, matching section D's retracted presence-only
  finding.** Pooled AUC ~0.51 for all three variants (0.5057/0.5078/0.5065,
  p=0.51-0.63) -- no existence signal once pooled across all 6 projects.
  carleson alone clears significance (count/total-len/max-len =
  0.842/0.842/0.842, p=0.033/0.039/0.039 -- but n=3 negatives, so this is
  suggestive at best, not the solid per-project finding it looked like in an
  earlier, differently-labeled pass); every other project is flat or mildly
  reversed (brownian-motion ~0.47, ergodic-theory ~0.52, flt ~0.49, pfr
  ~0.52, sphere-eversion 0.623 but n=5 negatives). Consistent with section
  D's finding that nested environments are heavily concentrated in carleson
  specifically -- but this existence-question version doesn't clear the bar
  as a general cross-project feature, and the carleson-specific read should
  be held loosely given how few negatives back it now.

---

### LaTeX custom-macro / Lean-notation vocabulary correspondence -- CHECKED, confirmed to exist, folded into the symbol-overlap result above
- **Idea**: Blueprint `macros/common.tex`/`preamble/common.tex` files define
  project-specific LaTeX macros for domain notation (e.g. presumably
  something like `\bbH` for entropy, `\bbI` for mutual information, `d[X;Y]`
  for Ruzsa distance in PFR). The corresponding Lean project usually defines
  matching `notation`/`prefix`/`infix` declarations for the same concepts.
  Whether an NL statement uses a particular custom macro could restrict
  candidates to Lean declarations that use the matching Lean notation (or
  reference the Lean declarations that define it) -- essentially a
  vocabulary-level restriction one step more structured than plain token
  overlap.
- **Verdict**: Confirmed real (grepped PFR's `.lean` files directly): Lean
  defines `notation3 "d[" X " # " Y "]" => rdist X Y`,
  `` notation3 "I[" X " : " Y "|" Z "]" => condMutualInfo X Y Z volume ``, etc,
  matching the blueprint's own `$d[X_1;X_2]$`/`$I[U:V|S]$` LaTeX macros
  (seen directly in `entropy_pfr.tex`) almost character-for-character --
  this is a deliberate, human-authored correspondence, not a coincidence.
  **This is exactly the mechanism behind the "raw source beats `typeFull`
  in notation-heavy projects" bonus finding folded into the symbol-overlap
  entry above** -- rather than building a separate macro-name-to-Lean-
  notation-name lookup table (which would need per-project, hand-curated
  mappings and wouldn't generalize), simply reading the Lean declaration's
  *raw source signature* already gets this correspondence for free, since
  the author wrote it using the matching notation directly. Treat that
  entry as the practical, already-tested version of this idea; a hand-built
  macro-lookup table might still add a little more precision on top but
  wasn't tested separately, since the free version already captured most of
  the effect in the projects where it matters.
