# Is Bertozzi-group inexact attributed subgraph matching useful for blind subgraph recovery?

**Paper.** Thomas K. Tu, Jacob D. Moorman, Dominic Yang, Qinyi Chen, Andrea L. Bertozzi,
"Inexact Attributed Subgraph Matching", *2020 IEEE International Conference on Big Data*,
pp. 2575–2581. <https://www.math.ucla.edu/~bertozzi/papers/InexactMatching2020.pdf>

**Our problem.** Given a natural-language node (a blueprint statement), recover its
blueprint neighborhood — while blind to the annotations (`\lean{}`, `\uses{}`, …) that
`subgraphs/nodes.py` strips before embedding.

**Verdict: not usable as a drop-in method. Low direct efficacy, moderate indirect value.**
Two of its ideas are worth lifting (a LAP-based consistency re-ranker, and its symmetry
analysis), but the algorithm as published is aimed at the opposite corner of the problem
space from ours, and its own experiments predict it would fail on our instance.

---

## 1. What the paper actually does

Given a **template** `Gt` and a **world** `Gw`, both attributed, find a **one-to-one**
`f : Vt → Vw` minimizing a graph-edit-distance cost

```
C(f) = Σ_{t∈Vt} DV(t, f(t))  +  Σ_{e∈Vt×Vt} DE(e, f(e))         (Eq. 2)
```

where `DV` is a user-supplied node-attribute distance and `DE` folds together edge
substitution / addition / deletion costs.

The method: decompose `C` into per-node local costs (Eq. 3), lower-bound each by
`B(t,w)` (Eq. 4), then tighten the sum into a **global bound** `G` by requiring `f` be
1-1 — which makes it a rectangular linear assignment problem, solved with a modified
Jonker–Volgenant algorithm (Eq. 6). Those bounds become the heuristic for a guided
depth-first search with backtracking and threshold pruning (§II-D), which returns
*provably optimal* solutions, all solutions within `ε`, or top-`k`.

Evaluated on exactly one dataset: **AIDA v2.1.2** (DARPA-MAA, PNNL) — a news-derived
knowledge graph, world = **98,817 nodes / 138,127 edges**, three templates of **11–33
nodes** with six noise levels each (A = noiseless, F = noisiest). No comparison against
any competing matcher.

---

## 2. Why it does not fit — five structural mismatches

### 2.1 It requires as input the very thing we are trying to recover

ASM takes the template graph — nodes **and edges** — as given. Our unknown *is* the edge
set. `\uses` and `\lean` are stripped together by the same regex in
`subgraphs/nodes.py` (`_WITH_ARG = ("lean", "uses", "proves", "discussion", "alsoIn")`),
so under a strict reading of "blind to the blueprint indicators" we have `Vt` but no
`Et`. With `Et = ∅` the edge terms of Eq. 2 vanish and the whole apparatus collapses to
`argmin_w DV(t,w)` — i.e. exactly the nearest-neighbour retrieval that
`Retriever.search` already performs. The graph machinery contributes nothing.

**The one framing where the paper applies:** assume `\uses` is available and only
`\lean` is hidden. Then template = the NL statement DAG, world = the Lean dependency
DAG, and the task is "embed the blueprint's proof skeleton into Mathlib." That is a
legitimate and interesting formulation. §2.2–2.5 assume it, and it still does not work.

### 2.2 We live permanently in the paper's own worst-case regime

This is the strongest evidence against, and it comes from the paper itself. Table III
tracks equivalence classes as label information degrades:

| Template          | 1A | 1B | 1C | 1D |   1E |   1F |
|-------------------|---:|---:|---:|---:|-----:|-----:|
| Type label only   | 37 | 67 | 45 | 73 |   36 |   67 |
| Full label        | 37 | 95 | 46 |105 | 1686 | 1692 |

and Table II shows solution counts going 6 → 6,120 → 324 → >392k → >382k → >400k across
the same noise sweep. Their diagnosis, verbatim:

> "If we introduce noise into a problem, say by removing a template node's label, then
> effectively the labels of the world graph become irrelevant as the label cost will be
> the same."

Our `DV` would necessarily be something like `1 − cos(lean-finder(NL text),
lean-finder(Lean decl))`. That is an inherently **low-contrast, near-tie-saturated**
signal — Mathlib is dense with near-duplicates (`.mp`/`.mpr` halves, primed variants,
`_le` vs `_lt`, the same lemma restated at four generality levels). We never get their
sharp discrete match (`rdf:type` equality either holds or does not). So we do not start
at 1A; we start at **1E/1F** — the regime where their algorithm ran 35.9–46.5 hours,
timed out, and returned >400k equal-cost solutions.

### 2.3 Scale is wrong in the dimension that hurts most

| | AIDA world | Mathlib (`4a7edd35ec`) |
|---|---:|---:|
| Nodes | 98,817 | **342,591** declarations |
| Edges | 138,127 | ~3–5M (est.) |
| Avg degree | **1.4** | **~10–15** |

AIDA at degree 1.4 is nearly a forest. Sampling direct dependencies via the Mathlib KG
gives 9 (`Continuous.comp`), 13 (`Finset.sum_congr`), 21 (`MeasureTheory.integral_add`)
— an order of magnitude denser per node, on 3.5× the nodes.

Against that, the paper's stated complexities: the naive bound costs
`O(|Vt||Vw| · avgtime(B))` where `B` itself minimizes over `Vw`; the constrained global
bound needs "a LAP of size `(|Vt|−1) × (|Vw|−1)` for each `tc ∈ Vt` and `wc ∈ Vw`",
naively `O(|Vt|²|Vw|³)`. At `|Vw| ≈ 3.4×10⁵` this is not a constant-factor problem. The
authors do not claim to have solved it — "we expect that there are more efficient ways
to solve the LAPs" is left as future work — and they already needed 46.5 hours on a dual
12-core Xeon workstation for a 33-node template against the *sparse* 100k world.

### 2.4 Injectivity is the wrong constraint for NL→Lean

`f` must be 1-1, and this is load-bearing rather than cosmetic: one-to-one-ness is
exactly what licenses the tighter LAP bound of Eq. 6. But blueprint→Lean grounding is
genuinely many-to-many — one blueprint lemma routinely lands on a statement plus helper
lemmas plus an instance, and several blueprint statements can share one Lean definition.
Forcing a bijection either discards true matches or fabricates false ones, and relaxing
it invalidates the paper's main bound.

### 2.5 Graph edit distance is the wrong objective for a dependency graph

GED treats edge addition as noise to be penalized. But blueprint `\uses` and Lean
dependency edges differ **systematically, not randomly**: Lean proofs cite plumbing no
blueprint would ever mention. In the three samples above that is `Eq.mpr`, `congrArg`,
`id`, `instHAdd`, `OfNat.ofNat`, `One.toOfNat1` — roughly half of `integral_add`'s
dependencies are lean-core bookkeeping. So the *correct* match carries a large,
structured edge-addition cost, and a uniform `D+` would score truth badly. Fixing that
means hand-designing `D+` to discount plumbing — at which point the objective, not the
search, is doing the real work, and the search is an expensive way to cash it in.

---

## 3. What is worth taking

**(a) The bound structure as a cheap re-ranker.** The good idea is Eq. 5 → Eq. 6: score
candidates locally, then tighten by solving *one* rectangular LAP that enforces global
one-to-one consistency. Ported to us: take lean-finder's top-`k` per NL node (so the
candidate set is `10·|Vt|`, not 342k), build a cost matrix from cosine distance plus
structural agreement with neighbours' candidates, and call
`scipy.optimize.linear_sum_assignment` **once**. That is a small addition over the
existing `Retriever.search_nodes`, runs in seconds, and captures most of the value.
Skip §II-D's backtracking DFS entirely — it is the expensive part and the part we cannot
afford. Restricting candidates this way is the paper's own Appendix B suggestion ("the
set `Vw` iterated over in the minimization can often be reduced").

**(b) The symmetry warning, which is real for us.** §III-A and Table II show
structurally equivalent nodes generating combinatorially many equal-cost solutions
(1B: 6,120 solutions → 2,520 representatives). Mathlib has this in abundance. The
practical consequence: any grounding we produce should report an **equivalence class**
per NL node, not an arbitrary tie-break among indistinguishable candidates. The
follow-up, "Structural Equivalence in Subgraph Matching" (arXiv 2301.03161), develops
exactly this machinery.

**(c) `premise_search` as an exact duplicate detector.** For (b) specifically, we do not
need to estimate equivalence classes — `ax-lgs-mathlib`'s `premise_search` computes a
strict version of one directly, by content-hashing proof-erased binder/target types
(matched up to variable renaming and universes, *not* up to definitional equality). On
`Continuous.comp` it returns one candidate sharing the target shape
(`ContinuousOn.comp_continuous`, 4 shared premises) and correctly excludes
`ContinuousAt.comp` / `ContinuousOn.comp` / `ContinuousWithinAt.comp`, whose conclusions
have different shapes — i.e. it separates exactly the family that embedding similarity
cannot. This gives a **third signal**, orthogonal to both the text embedding and the
dependency-topology term of Eq. 4:

| Signal | Basis | Failure mode |
|---|---|---|
| lean-finder embedding | semantic similarity of statement text | saturates on near-duplicates |
| dependency topology (Eq. 4) | where neighbours' candidates sit | mutually-consistent wrong assignments |
| `premise_search` | exact statement-shape hash | blind to defeq-but-differently-stated |

Its strictness cuts both ways: recall is limited, but false positives should be near
zero, which is what a tie-break collapser wants.

---

## 4. Better-fitting alternatives

1. **Fused Gromov-Wasserstein** — Vayer, Chapel, Flamary, Tavenard, Courty, "Optimal
   Transport for structured data with application on graphs", ICML 2019. Literally
   attributed-graph matching combining feature and structure distance, but yields a
   **soft coupling**, tolerates size mismatch, requires no injectivity, and solves in
   seconds via Sinkhorn. Right shape for "give me a neighbourhood," not a single map.
   **Try this first.**
2. **Seeded graph matching / percolation** (Yartseva–Grossglauser). We have
   high-confidence seeds — the NL nodes where retrieval is unambiguous — and want to
   propagate outward. That is precisely the setting.
3. **The same group's filtering line** — Moorman, Chen, Tu, Boyd, Bertozzi, "Filtering
   Methods for Subgraph Matching on Multiplex Networks", IEEE Big Data 2018. The
   constraint-propagation half of the story: prunes candidate sets instead of
   enumerating solutions, and scales far better than the DFS in the 2020 paper.
4. **Premise selection.** Our problem is a close relative of premise selection, which in
   the ITP literature is a supervised *ranking* problem with strong existing baselines
   rather than a combinatorial matching problem — worth reading across to.

   Note that `ax-lgs-mathlib`'s `premise_search` is **not** that, despite the name, and
   is not an NL→Lean tool: it requires an exact fully-qualified declaration name (it
   cannot elaborate a free-text goal) and matches on content-hashed statement *shape*.
   `search` is the natural-language-facing tool. See §3(c) for where `premise_search`
   does genuinely help.

---

## 5. Where the paper *would* win

If we had a clean, small, well-labelled template and needed **all** optimal matches with
a proof of optimality — an audit or enumeration task — this is a good tool; that
guarantee is its genuine contribution. Our problem wants a ranked shortlist under heavy
label noise at 3×10⁵ scale. Opposite corner.

## Caveats on this assessment

Judged from the paper text alone; no implementation was obtained or benchmarked. The
Mathlib edge-count figure is extrapolated from a 3-declaration fan-out sample, not a
full graph traversal — the order of magnitude is safe, the precise multiple is not.
