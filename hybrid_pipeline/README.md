# Hybrid GBM-A + LLM triage pipeline

Packaged version of the triage design discussed in this project: GBM-A
ranks each NL row's top-K Lean candidates, the calibrated score alone
auto-accepts/auto-rejects the easy ends of the distribution, and an LLM
adjudicates only the ambiguous middle. Goal is for a coworker with LLM
call access to pull this repo and run it end to end without needing the
rest of this project's context.

## How to run (current, 2026-10-04)

The paper's numbers come from this path; every learned choice is made
leave-one-project-out. Results and settings:
[`../results/paper_table1_lopo_2026-10-04.md`](../results/paper_table1_lopo_2026-10-04.md).

| Step | Script | What it does |
|---|---|---|
| 1. Triage band per fold | `nested_triage.py` | Picks (t_accept, t_reject) inside each fold by the rule in `config.py`; writes `data/nested_accept_tier.csv` and the gray zone `data/nested_triage_gray_zone.jsonl`. No LLM call. |
| 2. LLM adjudication | `run_nested_opus55.py` | Judges the gray zone on `claude-opus-5-5` via Vertex AI (`.env`: `GOOGLE_CLOUD_PROJECT`, region `global`); verdicts cached in `data/nested_opus55_cache.json`. `--dry-run`, `--limit N`, `--score-only`. |
| 3. Score | `run_nested_opus55.py --score-only` | Accept tier + matches vs all 1,680 reference edges -> `data/nested_hybrid_results.csv`. |
| Tao transfer (Table III) | `tao_transfer.py prepare / run / score` | Same pipelines with their all-six settings, scored on `tao-analysis`'s 545 core edges. |

The deterministic pipeline is `../scripts/blueprint_generation/gbm_v2/hungarian_match_a.py`
(fully nested, see `nested_lopo.py`); the LLM-judge baseline is
`../llm-matching/baselines/run_judge_opus55.py`; the cosine baseline is
`../scripts/blueprint_generation/baselines/cosine_threshold_lopo.py`.

The prompt is `build_batch_requests.py`'s v2 text with leanblueprint markup
(`\label`, `\lean`, `\uses`, `\leanok`) stripped from every NL statement.

Everything below documents how the pipeline was developed (pooled
thresholds, the Gemini batch path, prompt v1 -> v2); the files it names under
`data/` without a `nested_` prefix are those earlier runs.

## History: stage status as of 2026-08-09

`score_and_triage.py` -> `build_batch_requests.py` -> `submit_batch_jobs.py`
(Gemini batch) -> `build_verdicts_from_batch.py` -> `combine_and_evaluate.py`.
The paper's v2 runs later went through `call_claude_models.py` (Opus 5) instead
of the Gemini batch scripts.

## Stage 1: `score_and_triage.py`

No LLM call. For every project, scores every (NL, Lean) pair with that
project's LOPO fold model (same methodology as `../scripts/blueprint_generation/gbm_v2/hungarian_match_a.py`),
takes each NL row's top `config.TOP_K` candidates, and sorts each into:

- **accept** (score >= `config.T_ACCEPT`) -> `data/accept_tier.csv`, a final
  prediction, no LLM needed.
- **reject** (score <= `config.T_REJECT`) -> dropped, counted only.
- **gray** (everything between) -> `data/gray_zone_candidates.jsonl`, one row
  per NL statement with *all* of that statement's gray candidates grouped
  together, so Stage 2 can ask about them in a single LLM call instead of
  one call per candidate pair.

Run: `python score_and_triage.py`. Current output (K=10, t_accept=0.90,
t_reject=0.05, pooled over all 6 projects):

```
TOTAL  accept=504 (P=0.9583)  reject=15607  gray=3209 (1494 nl_rows, 0.773 calls/nl_row)  true_edges=1680
```

i.e. 504 edges predicted for free at ~96% precision, 15607 candidates
dropped for free, and **1494 real LLM calls** needed to adjudicate the
1932 NL rows that have at least one ambiguous candidate (0.77 calls per
NL row on average -- most rows need zero calls).

### Why these thresholds

From `../scripts/blueprint_generation/gbm_v2/triage_pipeline_oracle.py`'s sweep
(`../formalizes_gbm_v2/triage_pipeline_oracle_sweep.csv`), which
assumes a *perfect* LLM on the gray zone to isolate what the thresholds
alone are responsible for: under that assumption, precision and recall
move together, not against each other -- the accept tier's false-positive
count is fixed by `T_ACCEPT` alone (~15-20 out of 1680 true edges for
T_ACCEPT in 0.90-0.99) and barely changes with `T_REJECT`, so widening the
gray zone (lower `T_REJECT`) only trades LLM call volume for how close you
get to the ceiling -- it doesn't trade precision for recall. K=10,
T_ACCEPT=0.90, T_REJECT=0.05 is the cheapest point that already beats the
no-LLM Hungarian baseline (P=0.83, R=0.71, from
`../formalizes_gbm_v2/hungarian_match_results.csv`) on both axes at
~1.4 oracle-gray-zone-candidates/row; T_REJECT=0.02 buys recall up to
~0.87 for ~3x more. Change `config.py`'s constants and re-run Stage 1 to
try a different point -- no retraining needed, the LOPO models are cheap
to re-score against.

**Ceiling, regardless of thresholds:** recall tops out around 0.88-0.89
even with an unlimited LLM budget, because 9-13% of true edges (K=10 vs
K=20) never appear among GBM-A's candidates at all -- a retrieval gap, not
something an LLM adjudication step can fix.

### A bug the oracle sweep had that this stage doesn't

Two things worth knowing if you go back to `triage_pipeline_oracle.py`'s
numbers:

1. **Float32 comparison bug (fixed 2026-08-09).** Its `classify()` compared
   `np.float32` calibrator outputs directly against Python `float`
   thresholds. NumPy 2.x's NEP 50 promotion casts the Python float *down*
   to float32 for that comparison instead of widening the array value to
   float64, so e.g. `np.float32(0.9) >= 0.90` evaluates `True` even though
   the true widened value (`0.8999999761581421`) is below 0.90. Isotonic
   calibration output is piecewise-constant, so an entire plateau can land
   on the wrong side of a threshold this way -- inflated one project's
   (brownian-motion) accept-tier true-positive count 76 vs the correct 14
   before the fix. Now fixed (`.tolist()` before comparing, matching this
   stage's approach); the pooled sweep numbers above already reflect the
   fix and only moved by a couple points (the per-project effect was much
   larger than the pooled one).
2. **Scope gap, not yet fixed there.** `classify()` skips any NL row with
   zero true local matches entirely (`if not true_set: continue`) --
   meaning its precision numbers never charge the pipeline for a false
   accept on a statement that has no formalization at all. This stage
   does *not* skip those rows (every NL row's candidates get triaged,
   which is what a real deployment needs, since you don't know in advance
   which rows have no true match) -- one reason this stage's accept_fp
   (21 pooled at T_ACCEPT=0.90) is a couple points higher than the
   (undercounted) sweep's (19). The effect is small at this operating
   point but would matter more near a calibration plateau.

## Config

`config.py` -- `TOP_K`, `T_ACCEPT`, `T_REJECT`, and the data/category-A-csv
paths. Everything downstream reads from here; there's no need to touch
the per-stage scripts to try a different operating point.

## Other diagnostics

`threshold_breakdown.py` -- accept/reject precision broken out per
individual threshold, decoupled from each other (unlike the paired sweep
above). `dynamic_k_analysis.py` -- checked whether the fixed `TOP_K=10`
cutoff was truncating the gray zone; conclusion was no (only 1 of 1680
true edges would be rescued by dropping the cap), so K stays fixed.

## Stages 2-5: the LLM half

2. **`build_batch_requests.py`** -- reads `data/gray_zone_candidates.jsonl`,
   renders each row through `PROMPT_hybrid_pipeline.md`'s system
   instructions/template (embedded verbatim in this script -- keep both in
   sync if the prompt changes), writes `data/batch_requests.jsonl`. Per-NL-row
   calls, one per row with a gray candidate, showing both the already-accepted
   nodes (as settled context, not to be re-judged) and the gray candidates
   (numbered, to be judged) -- name + content only, no GBM-A score/rank.
3. **`submit_batch_jobs.py`** -- uploads that file and submits one Vertex AI
   Batch job (`gemini-3.1-pro-preview`, `global` location). **The paid step --
   see Status above before running for real.**
4. **`build_verdicts_from_batch.py`** -- once the job completes and its output
   JSONL is downloaded to `data/batch_output/predictions.jsonl`, reshapes it
   back into `data/gray_zone_verdicts.jsonl`, one row per NL statement with
   its LLM verdicts joined back to the original candidates.
5. **`combine_and_evaluate.py`** -- unions Stage 1's accept-tier predictions
   with Stage 4's gray-zone matches into one final predicted edge set per
   project, scores against ground truth, writes
   `data/final_pipeline_results.csv`. Also reports raw gray-zone LLM accuracy
   (correct matches / false accepts / false rejects) so you can see how much
   of `triage_pipeline_oracle.py`'s perfect-oracle ceiling the real prompt
   actually captures.

### Prompt v2 (2026-08-10) -- what changed and why

v1's real (non-oracle) run on the sphere-eversion slice (67 rows, real
`gemini-3.1-pro-preview` output) scored gray-zone precision 0.7164 --
19 false accepts, 6 false rejects. Reading every one of those 25 cases
directly turned up patterns the prompt itself was silent on or actively
working against:

- **False accepts clustered on near-duplicate candidates** (a primed vs.
  unprimed lemma, a pointwise vs. global variant, a parametrized vs.
  unparametrized one) -- v1 judges each candidate independently, so it had
  no mechanism to notice two candidates were the same underlying claim
  under different hypotheses and pick the wrong one, or credit both.
- **False accepts on constructors/smart-constructors** that just restate a
  definition's own hypotheses to build an instance of it, rather than
  asserting the concept (`ctor`-kind ones are now hard-gated upstream --
  see [hard_gates.py](../scripts/blueprint_generation/shared/hard_gates.py)
  -- but the same shape of `def` can recur).
- **False rejects from over-applying the "proof ingredient" exclusion** to
  auxiliary lemmas that the source blueprint itself credits as part of a
  statement's formalization (a bespoke bound/estimate introduced only to
  establish this one claim, not general-purpose machinery).
- v1's "aim for complete coverage" framing (`final_coverage`) creates
  pressure to force a marginal candidate to "match" just to close a
  coverage gap, when the honest cause is a retrieval gap (the true match
  isn't in the candidate pool at all) that no LLM verdict can fix.

v2's changes, all applied to `PROMPT_hybrid_pipeline.md` (see its System
instructions section for the full text):

1. **Grounding required for every verdict, not just matches.** `MATCH
   CRITERION` is reframed around requiring a pointer to specific NL
   content (or an explicit statement that none exists) -- this is the
   central change; the response schema now requires `justification` on
   every candidate instead of only on matches.
2. **Minimal covering set, not forced completeness.** New explicit
   instruction that the candidate pool is the product of imperfect
   retrieval, so an honestly partial/uncovered result is expected and
   should not be papered over; matches that merely duplicate an already-
   credited candidate without their own independent grounding are
   explicitly disallowed.
3. **Narrow, cautious carve-out for proof-specific helper lemmas** --
   allowed only when the lemma would not be useful for any other
   unrelated theorem, must be justified as such, and defaults to
   NO_MATCH on any close call (deliberately conservative, since the
   model was already over-crediting in the adjacent constructor case).
4. **`confidence` field added** (`high`/`medium`/`low`) per candidate,
   replacing v1's "do not rate your own confidence" instruction --
   surfaces uncertainty for potential downstream routing instead of
   forcing every borderline case into an unqualified binary verdict.
5. **Explicit global tie-break**: genuine, irreducible uncertainty
   defaults to NO_MATCH + confidence "low", matching the pipeline's
   current precision-first exposure (more false accepts than false
   rejects observed in v1).

An early draft also added an explicit NO-MATCH bullet for constructor/
restatement-style declarations, independent of the `ctor`-kind hard gate
-- reverted before the real run below; that idea was explicitly declined,
not approved.

Bumped `PROMPT_VERSION` to `hybrid-pipeline-v2` (`build_batch_requests.py`)
so v1 and v2 data never get mixed silently.

### v2 real-run result (sphere-eversion slice, same setup as v1)

Re-ran against the same real Vertex batch job setup as v1 (same model,
same project). Gray-zone precision **0.7164 -> 0.8621**; false accepts
**19 -> 8**; false rejects **6 -> 4**; combined (accept-tier + gray)
precision **0.7324 -> 0.8710**, recall **0.6420 -> 0.6667** (TP 52 -> 54,
FP 19 -> 8, FN 29 -> 27) -- precision, recall, and absolute correctness
all improved together, not a tradeoff.

Reading the remaining 8 false accepts / 4 false rejects directly:

- **Fixed**: every v1 false accept that was a constructor/smart-constructor
  restating a definition's own hypotheses (`DualPair.mk`,
  `SurroundingPts.mk`, `LocalisationData.mk`, `mkHtpyFormalSol`) is gone --
  partly the `ctor`-kind hard gate, partly (for the non-`ctor` `def` case)
  the minimal-covering-set framing. The "identical to candidate 1"
  duplicate-resemblance false accept is also gone.
- **NOT fixed at all**: the sibling-confusion pattern is untouched --
  the exact same three pairs from v1 (`OneJetSec.IsHolonomic` vs.
  `IsHolonomicAt`, primed vs. unprimed `inductive_htpy_construction`,
  `SurroundingFamilyIn` vs. `SurroundingFamily`) recur verbatim, each with
  a fully-grounded-*sounding* justification for the wrong member of the
  pair. Grounding-as-required-field does not help when both siblings can
  honestly point to overlapping textual support -- the missing piece is
  comparing them against each other, which no v2 change added.
- **`confidence` is not calibrated**: 136 of 137 verdicts across the slide
  said "high," including literally every remaining false accept and
  false reject. Self-reported confidence did not surface a single one of
  the errors that remain. Not useless in principle, but not doing its
  job as elicited here -- don't treat it as a reliable routing signal
  without further work.

This matches the plan from the multi-call-options discussion: the free,
prompt-text-only changes bought a real, one-directional improvement, but
the single largest remaining failure mode (sibling confusion) needs an
actual architectural change -- option D (cluster candidates, then a
dedicated discriminating call within each cluster) or option C
(decompose the NL statement into sub-claims first) are the live
candidates, not another prompt-text tweak.
