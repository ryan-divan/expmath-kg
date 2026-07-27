# Research plan: resolving non-bipartite NL--FL blueprint links

## Executive recommendation

Treat this as a **hierarchical structured-prediction and benchmark-construction problem**, not primarily as unsupervised clustering or global metric learning.

The two directions proposed by Baker should be retained as complementary proposal mechanisms:

1. **FL-canonical view:** de-elaborate/informalize each Lean signature into a faithful intermediate representation and controlled prose, then ask which explicit NL claim it supports.
2. **NL-canonical view:** atomize the TeX statement into claims with source spans, then assign Lean declarations to those claims.

The publishable method is a joint resolver that compares the two views, uses group-relative and graph features, performs constrained assignment over the whole NL neighborhood, and abstains when the views disagree. Latent cases should be discovered from **labeled outcomes and residual errors**, not from the current raw pair features alone.

## What the audit found

The local audit read the presentation, current code, and the four-database export without modifying project code.

- 949 `FORMALIZES` edges connect 802 NL groups to 937 distinct FL nodes.
- The actual one-NL-to-many-FL regime has only **237 edges in 90 NL groups**. The remaining 712 rows are one-to-one.
- Multi-FL group sizes are highly skewed: 62 groups of size 2, 19 of size 3, 4 of size 4, and only 5 larger groups.
- Multi-FL topology is interpretable: 47 groups have no internal dependency edge, 35 are dependency chains, 4 are disconnected with dependencies, and 4 are connected dense/cyclic structures.
- Topology is not a label. A reviewed chain contains a definition plus two explicitly stated conclusions; deleting the depended-on definition would be wrong.
- The rules and transformer informalizers agree on the top candidate by combined lexical containment in only **57.8%** of the 90 hard groups. Their multi-group Spearman correlation on that score is only 0.323.
- The 14-column metric matrix has rank 13 and infinite condition number. Several inputs are duplicates or deterministic transforms: `nl_depcount` and its percentile have Spearman 1; the same is true for `fl_depcount_project`; `sum_text` is constructed from the two directional containment features.
- Many current features cannot choose among siblings. `nl_indeg`, `nl_depcount`, and `nl_depcount_pct` are constant inside all 90 hard groups. `fl_indeg` varies in only one group.
- A project classifier reaches 60.9% group-held-out balanced accuracy from the current metric features, so project/style information is substantial.
- K-means on hard pairs reaches at most silhouette 0.324 for the current representation; its best `k=2` solution has NMI 0.350 with group size. This is descriptive structure, not evidence of semantic cases.
- The existing triplet file contains 107 judgments, but 65 are skips and only 42 are usable. SCML gives 75% satisfaction on the eight held-out triplets, identical to the covariance baseline. The current split is random over triplets rather than project/group held out.
- Twelve FL nodes link to multiple NL groups. Splits must therefore keep overlap-connected components together, not merely individual rows.

The practical implication is favorable: 90 groups are small enough to label exhaustively as a pilot benchmark, but too small and too project-imbalanced to support a strong generalization claim without expansion.

## Define the target before designing more features

Use a hierarchical annotation schema.

### NL atomic claims

Each NL group gets a lossless decomposition:

- `claim_id`
- exact TeX/AST source span(s)
- `shared_context_span_ids` for hypotheses copied into multiple claims
- normalized but faithful claim text
- claim type: definition, existence, property, direction, case, equality/inclusion/bound, or other

The exact source span is essential. A free-text subclaim alone cannot distinguish faithful extraction from a plausible paraphrase.

### Pair relation

For each `(NL, FL)` edge:

1. `direct`: yes / no / uncertain
2. if yes, `scope`: full statement / explicit subclaim
3. `claim_ids`: zero, one, or several NL claims supported by the FL declaration
4. if no, an audit reason: proof-internal helper / support definition not stated in NL / related but unstated / malformed source / other
5. evidence: NL source span(s), Lean signature fragment, and a short reason code

Keep uncertainty as a first-class label. Do not force ambiguous blueprint inconsistencies into a clean class.

### Group resolution

The final gold object is the resolved group: claims, kept/deleted edges, claim assignments, and provenance. Pair labels are projections of that object, not independent decisions.

## Gold-data protocol

1. Select 15 diverse groups for a codebook pilot, stratified by project, topology, multiplicity, and rules/transformer disagreement.
2. Have two annotators independently label the pilot while viewing NL text, Lean signatures, docstrings, and internal dependencies. Do not show metric scores during annotation.
3. Resolve disagreements, revise the codebook once, then freeze it.
4. Independently label all 90 hard groups. Report raw agreement plus Cohen's kappa for hierarchical categorical fields and span/set F1 for claim assignments. Adjudicate only after recording pre-adjudication labels.
5. Audit a stratified sample of one-to-one groups. They are useful weak positives, but a one-to-one blueprint edge is not automatically a correct full-statement match.
6. Version the snapshot and annotation decisions; preserve source spans, model versions, prompts, and adjudication history.

At 90 independent groups, a worst-case 95% interval for a group-level proportion is roughly +/-10 percentage points. This is enough to choose a direction, not to establish small improvements. Add at least two projects with substantial multi-FL neighborhoods before making a cross-domain claim.

## Representation and features

Organize features into explicit views and keep provenance features out of the predictive representation.

### Lean/FL view

- Declaration kind and docstring cues (`Part of Lemma`, `definition`, equation labels)
- Faithful `type_syntax` IR: binder count/types, forall/exists, top-level implications/conjunctions, relation/operator multiset, AST size/depth, head constants, normalized variables
- Signature only versus proof-body features as a controlled ablation
- Internal graph role: normalized in/out-degree, chain position, component, ancestor/descendant relation, distance to roots/leaves
- Deterministic controlled-English rendering and transformer informalization as separate views, never collapsed into one unexamined score

The audit's simple AST prototype varies inside 83/90 groups for node count, 77/90 for depth, 71/90 for binder count, and 64/90 for logical-connective count. These are better candidate features than group-constant NL degree columns.

### NL view

- TeX-AST clause structure and exact source spans
- shared hypotheses versus asserted conclusions
- explicit coordinators, cases, iff directions, definitions, existence-with-properties, compact notation carrying several facts
- formula/operator skeletons with alpha-normalized variables and retained constants/numerals
- local context: title, environment kind, adjacent definitions, and `uses` edges, logged separately for ablation

### Cross-view alignment

- Claim-to-FL embedding and cross-encoder scores
- Bidirectional entailment-style judgments: “does FL assert this claim?” and “does the claim cover all of FL's mathematical content?”
- Symbol/operator/head-constant alignment and numeric-constant agreement
- Logical-skeleton compatibility and complexity ratios
- disagreement between deterministic, transformer, embedding, and LLM views

### Within-group features

Use absolute and sibling-relative scores: rank, margin over the next candidate, distance from group median, complementary coverage of different NL atoms, and whether candidates duplicate or partition the same claim. These are the features that can actually resolve a group.

## Model architecture

### Stage 1: candidate generation

- Deterministically derive Lean IR and a controlled rendering.
- Generate a transformer informalization as an independent second view.
- Parse NL into atomic claim candidates with exact spans and shared contexts.

### Stage 2: alignment matrix

For each group, score every `FL x atomic-claim` pair with symbolic, embedding, cross-encoder, and LLM features. Retain all component scores and disagreement indicators.

### Stage 3: constrained group inference

Infer assignments jointly rather than classifying pairs independently. The resolver should support:

- one FL to one claim;
- several FL declarations jointly realizing one unified NL claim;
- one FL declaration supporting multiple explicit claims;
- dropped proof-internal nodes;
- uncovered NL claims and abstention.

Start with an interpretable integer program or factor graph whose weights are fitted on the gold pilot. Dependency edges should be soft factors, not hard deletion rules.

### Stage 4: selective LLM expert

Route only uncertain or structurally complex cases to an LLM with the whole group, both decompositions, and an evidence-constrained JSON schema. Require source spans, valid FL ids, confidence, and an abstain option. Use a different model family or human for final evaluation; the current pipeline uses `gemini-2.5-pro` as both proposer and judge, so a score of 5 is self-consistency rather than independent validation.

### Stage 5: auditable graph update

Write proposed edits to a review table first. Store original edge, proposed action, claim span, evidence, model/rule versions, confidence, and reviewer decision. Do not directly mutate the graph on self-approval.

## Latent-case discovery

Use the current topology as a preregistered first routing layer:

- no internal dependency: predominantly set/claim assignment;
- dependency chain: definition/property/helper disambiguation;
- disconnected dependency structure: multiple components or bundled cases;
- dense/cyclic structure: complex expert review;
- reverse multiplicity: one FL linked to several NL groups (12 FL nodes in this snapshot).

After gold labels exist, discover finer cases by clustering **error signatures and explanation codes**: confusion type, logical skeleton, view disagreement, topology, and model residual. Validate a proposed case only if it is reproducible under group bootstrap/prediction strength, appears across projects, has a coherent expert description, and produces a measurable routing benefit on held-out projects. Silhouette alone is insufficient; cluster methods produce partitions even without meaningful class structure. Prediction-strength validation is a suitable baseline.

## Baselines and ablations

Run all baselines on identical group/project splits:

1. keep-all blueprint baseline;
2. dependency-root/leaf heuristic;
3. deterministic informalization plus lexical overlap;
4. transformer informalization plus lexical/embedding overlap;
5. Lean Finder embedding ranker;
6. zero-shot pairwise LLM;
7. whole-group LLM using the existing prompt;
8. NL-decompose-first resolver;
9. FL-informalize-first resolver;
10. joint structured resolver;
11. joint resolver with selective LLM/human escalation.

Required ablations:

- rules vs transformer vs both;
- raw Lean vs faithful IR vs informalization;
- pair-only vs whole-group inference;
- absolute vs within-group-relative features;
- with/without dependency topology;
- with/without docstrings and proof bodies;
- independent judge vs same-model judge;
- source/project metadata excluded versus included as a leakage diagnostic.

## Evaluation

### Splitting

- Primary: leave-one-project-out.
- Secondary: grouped cross-validation within training projects.
- Keep every NL group together, and also join groups sharing an FL node into the same split component.
- Report topology- and multiplicity-stratified results.
- Keep synthetic or LLM-labeled data out of the test set.

### Metrics

- direct-edge decision: per-class precision/recall/F1, macro-F1, MCC, and PR-AUC;
- scope: full-versus-subclaim accuracy conditional on a direct match;
- claim assignment: macro set F1 and claim coverage;
- source grounding: token/span F1 or TeX-AST span IoU;
- group resolution: exact group match plus graph-edit precision/recall/F1;
- reliability: Brier score/ECE and selective risk-versus-coverage curves;
- uncertainty: fraction escalated to human review;
- efficiency: expert minutes per resolved group and LLM cost/latency.

Use a paired, NL-group bootstrap for 95% confidence intervals and paired tests between systems. Do not treat 237 rows as independent observations.

## Combining rules and LLMs rigorously

Convert each rule/model into a labeling function with abstention: topology rule, exact-name/docstring cues, controlled-render overlap, transformer-render overlap, embedding rank, logical-skeleton match, and LLM decomposition. Learn or calibrate their reliabilities on the human gold data rather than voting equally. Data programming provides the formal template for combining conflicting noisy sources, while recent weak-supervision benchmarking emphasizes that label-function design and evaluation choices matter.

Agreement can support high-precision auto-acceptance; disagreement is an uncertainty feature and active-labeling priority. The observed 57.8% top-candidate agreement demonstrates that neither informalizer should be used as ground truth.

## Immediate sequence

### Days 1--3

- Freeze the export and codebook draft.
- Replace global random triplets with a group-level annotation interface.
- Label/adjudicate 15 pilot groups.
- Implement deterministic Lean logical-skeleton and NL source-span extraction.

### Days 4--8

- Label the remaining 75 hard groups with two annotators.
- Establish all simple baselines and group/project splits.
- Measure inter-annotator agreement and class balance before training anything complex.

### Days 9--15

- Implement the two directional proposal systems and joint assignment.
- Add disagreement-driven selective escalation.
- Run ablations and error-cluster analysis.

### Next data milestone

- Add two or more projects with multi-FL structures, preserving one project as a genuinely untouched test domain.
- Re-run the full frozen protocol. Only then decide whether metric learning, a cross-encoder, or a small learned router is warranted.

## Publication horizon

For a workshop paper, the current data can support a credible taxonomy, gold pilot, dual-view resolver, and careful negative result about naive metric learning. For an ICLR main-track submission, the stronger story is: a released cross-project benchmark, a structured dual-view method, selective guarantees/auditing, and clear improvement over pairwise LLM and embedding baselines on unseen projects. The current 90 hard groups alone are not enough for that generalization claim.

Relevant precedent supports this positioning. [TheoremGraph](https://arxiv.org/abs/2606.25363) uses generated natural-language representations, embeddings, and an LLM judge for large-scale formal/informal linking; your opportunity is finer-grained, source-grounded resolution and stronger validation. [Lean Finder](https://arxiv.org/abs/2510.15940) shows the value of contrastive representations plus real human preference feedback, and explicitly observes a domain gap between generated informalizations and real queries. [FActScore](https://aclanthology.org/2023.emnlp-main.741/) provides precedent for atomic decomposition plus evidence checking. [Data Programming](https://proceedings.neurips.cc/paper/2016/hash/6709e8d64a5f47269ed5cea9f625f7ab-Abstract.html) and the [BOXWRENCH weak-supervision benchmark](https://proceedings.neurips.cc/paper_files/paper/2024/hash/dd26d03d50af993ed052578c730e9729-Abstract.html) motivate calibrated fusion of noisy rules. [Prediction strength](https://doi.org/10.1198/106186005X59243) provides a defensible cluster-validation baseline. Work on [LLM judge position bias](https://aclanthology.org/2025.ijcnlp-long.18/) argues for order swaps and independent validation, and [conformal factuality](https://proceedings.mlr.press/v235/mohri24a.html) motivates a back-off/abstention framing rather than forced answers.

## Go/no-go criteria

Proceed to case-specific modeling only if:

- the annotation codebook reaches acceptable agreement;
- at least two cases recur across projects;
- a router improves held-out group resolution over a single global model;
- gains survive group-bootstrap confidence intervals;
- the selective system improves precision at a stated coverage.

If these fail, the honest result is that a small, stable topology taxonomy plus group-context LLM and human abstention is better than latent clustering. That would still be a useful engineering outcome, but it should not be sold as discovered semantic structure.
