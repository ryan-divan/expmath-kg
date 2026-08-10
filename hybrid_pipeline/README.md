# Hybrid GBM-A + LLM triage pipeline

Packaged version of the triage design discussed in this project: GBM-A
ranks each NL row's top-K Lean candidates, the calibrated score alone
auto-accepts/auto-rejects the easy ends of the distribution, and an LLM
adjudicates only the ambiguous middle. Goal is for a coworker with LLM
call access to pull this repo and run it end to end without needing the
rest of this project's context.

## Status (2026-08-09)

| Stage | Script | Status |
|---|---|---|
| 1. Score + triage | `score_and_triage.py` | done, tested |
| 2. Build LLM batch requests | `build_batch_requests.py` | done, tested (renders real rows correctly) |
| 3. Submit batch job | `submit_batch_jobs.py` | **code written, never run -- real money/API call, needs a go/no-go before executing** |
| 4. Parse verdicts | `build_verdicts_from_batch.py` | written, **untested** -- no real batch output exists yet to run it against |
| 5. Combine + evaluate | `combine_and_evaluate.py` | written, **untested**, same reason |

**Not yet ready to run end to end.** Everything before the actual LLM call
is done and verified against real data. Stages 3-5 are written by mirroring
`../llm-matching/ordering-ablation/`'s Vertex AI Batch pattern
(`submit_batch_jobs.py` / `build_verdicts_from_batch.py`) but have never
touched the real API, so treat them as a first draft to smoke-test, not a
verified path -- in particular:
- `submit_batch_jobs.py --dry-run` first, always, before a real submission.
- Start with a small slice of `data/batch_requests.jsonl` (e.g. one
  project) rather than all 1494 rows, to catch a schema/prompt problem
  before paying for the full run.
- `requirements.txt` picked up `pandas`, `scikit-learn`, `xgboost`,
  `google-genai`, `google-cloud-storage` this session -- they were missing
  even though `llm-matching/` already depended on two of them. Run
  `pip install -r requirements.txt` before anything else.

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
