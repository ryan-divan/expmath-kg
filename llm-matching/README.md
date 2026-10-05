# LLM blueprint judge

Given one NL statement's top-10 cosine candidates, ask an LLM to decide which
(if any) formalize it - completely, partially, or not at all - instead of
relying on a fixed similarity/structural threshold like `matching/matcher.py`
or the other `matching-trials/` methods do.

## Runs at a glance

Four judging runs exist in this folder's history, in chronological order.
**Scope differs per run - "all seven projects" and "six of seven projects"
are NOT the same set** (localic-caratheodory is excluded from run 2 but
present in run 4), so don't compare numbers across rows without checking the
Scope column first.

| # | Run | Model | Prompt(s) | Arm(s) | Scope (rows) | Cost | Detail |
|---|---|---|---|---|---|---:|---|
| 1 | Original judge run, 2026-08-05/06 | `gemini-2.5-pro` | v1, **pre-patch** (never rerun against the 2026-08-06 exclusion-criteria fix) | one - undisclosed cosine-descending order (a positional-leak confound, later fixed by run 2's arm 1) | all 7 projects (1,989 rows) | not itemized | [Original judge run](#original-judge-run-superseded-2026-08-07) below - superseded, kept for the record |
| 2 | Gemini prompt/ordering ablation, 2026-08-06 -> 2026-08-10 | `gemini-3.1-pro-preview` | v1, v2, v3 (9 combinations) | random, ranked, ranked_cosine | 6 of 7 projects, localic-caratheodory excluded (1,932 rows/arm: 1,000 carleson+ergodic-theory+pfr + 932 sphere-eversion+flt+brownian-motion) | $199.97 | original 3-project results in [Prompts](#prompts) below; combined 6-project results in [Extending the Gemini ablation to six projects](#extending-the-gemini-ablation-to-six-projects-sphere-eversion-flt-brownian-motion-2026-08-10) |
| 3 | claude-opus-5 rerun, effort="max", 2026-08-07 | `claude-opus-5` (Vertex) | **v1 only** - existed to validate the patched v1 prompt on a second model, before v2/v3 were even written | random, ranked, ranked_cosine | carleson + ergodic-theory + pfr only (1,000 rows/arm) | ~$186.67 | [Second model rerun](#second-model-rerun-claude-opus-5-effortmax-2026-08-07) below |
| 4 | claude-opus-5 rerun, effort="high", 2026-08-09 | `claude-opus-5` (Vertex) | **v3 only** | **ranked_cosine only** | all 7 projects, including localic-caratheodory (1,989 rows) | ~$99.08 | [Third model configuration](#third-model-configuration-claude-opus-5-efforthigh-prompt-v3-only-ranked_cosine-arm-all-seven-projects-2026-08-09) below |
| 5 | **paper run**, claude-opus-5-5, effort="high", 2026-10-04 | `claude-opus-5-5` (Vertex) | v3, `\label`/`\lean`/`\uses`/`\leanok` stripped | ranked_cosine | 6 projects (1,932 rows) | $68.57 | `baselines/run_judge_opus55.py`; P .721 / R .866 / F1 .787 / F2 .832 vs all 1,680 edges -- see `../results/paper_table1_lopo_2026-10-04.md` |

Run 4 is the narrowest of the four by design (one prompt version, one
ordering arm) - it exists to check whether `effort="high"` gets comparable
quality to run 3's `effort="max"` for less spend (see that section), not to
repeat the full v1/v2/v3 x 3-arm grid at a third model.

## Original judge run (superseded 2026-08-07)

**Superseded by [baselines/](baselines/) - see that folder for
the current pipeline.** This folder's own stage-1/stage-2 gemini-2.5-pro judge
run (the scripts that produced `old-judge-run/data/llm_blueprint_verdicts_all7proj_20260806_gemini-2.5-pro.jsonl`
and `old-judge-run/data/llm_blueprint_verified_all7proj_20260806_gemini-2.5-pro.jsonl`) used a prompt that predates the
2026-08-06 specialization/generalization/proof-ingredient exclusion patch
below (the fix for a 0.50 slot-precision issue) and was never rerun against
it - the call/verify scripts (`old-judge-run/call_llm_blueprint_judge.py`,
`old-judge-run/call_llm_judge_verify.py`, `old-judge-run/PROMPT_llm_judge_verify.md`) were removed
2026-08-07 as superseded once `baselines/` validated the patched
prompt on `claude-opus-5`. Their output data stays in `old-judge-run/data/` for the record.
`old-judge-run/collect_llm_blueprint_candidates.py` and `old-judge-run/evaluate_llm_blueprint.py` remain -
both are still live dependencies of `baselines/`.

### Data source

Reads the per-project cosine-similarity blocks straight from the main
`matching/data/<project>.npz` files (`cos`, `truth`, `lean_name`/
`lean_module`/`lean_kind`, `nl_text`/`nl_title`/`nl_kind`) - **not** a
separate snapshot. This trial is a different judging method on the same
candidates `matcher.py` uses, not a different data universe (unlike
`matching-trials/hungarian`, which does use its own snapshot - see that
folder's README).

### Pipeline

1. `old-judge-run/collect_llm_blueprint_candidates.py` - the non-LLM half. Plain top-10
   `cos` ranking (deliberately simpler than `matcher.py`'s RRF/softmax
   selection) per NL statement, enriched with each candidate's real Lean
   statement text. Writes `old-judge-run/data/llm_blueprint_candidates_all7proj_20260806.jsonl` (1,989 NL
   rows x 10 candidates = 19,890 slots; `true_fl_idx`/`cos` are kept in the
   file for later scoring only - never sent to the LLM).
2. The actual judge call, plus the baselines and model comparison
   built on top of it, now live entirely in
   [baselines/](baselines/) - see that folder's README for the
   current pipeline (candidates above -> per-arm datasets -> `claude-opus-5`
   -> scoring). `old-judge-run/evaluate_llm_blueprint.py` here supplies the shared
   scoring/statistics functions `baselines/`'s evaluators import.

```
python old-judge-run/fl_statement_pull.py               # Neo4j -> old-judge-run/data/fl_statements_all7proj_20260806.pkl (all 7 project DBs)
python old-judge-run/collect_llm_blueprint_candidates.py  # -> old-judge-run/data/llm_blueprint_candidates_all7proj_20260806.jsonl
```

### Statement text: two sources, one surprising finding

`get_statement()` tries Neo4j's `FormalLanguageEntity.statement` first
(`old-judge-run/fl_statement_pull.py` -> `old-judge-run/data/fl_statements_all7proj_20260806.pkl`), falling back to
`old-judge-run/lean_source.py`'s local-`.lean`-file regex scan only if Neo4j's is null.

**gda's own documented Neo4j gap turned out to be stale.**
`gda/analysis/lean_source.py`'s docstring claims
`FormalLanguageEntity.content`/`.statement` come back NULL (checked there for
carleson/pfr) and works around it by regex-scanning local `.lean` files
instead. Live-querying all 7 of this trial's Neo4j databases directly
(2026-08-05) found both properties populated at 93-100% in every one,
including `flt` (99.7%) and `localic-caratheodory` (99.1%) - the two projects
with no local checkout under `projects/` at all. These databases were
evidently re-ingested with a fixed extractor since gda's finding was written -
don't trust that docstring's NULL claim without re-checking live. Better
still, `.statement` is already signature-only (elaborator-derived, not
text-truncated): on a case a hand-rolled regex truncator got wrong
(`RelMfld`, sphere-eversion - the regex produced a near-useless
`'def RelMfld'`), Neo4j's `.statement` correctly kept the doc-comment,
`@[reducible]` attribute, and the defining RHS, since this `def` has no
explicit return type to stop at.

In the actual run, all 19,890 candidate slots resolved via Neo4j - the local
regex fallback (`old-judge-run/lean_source.py`, validated separately at 99.8% clean cut
points / 69% average character reduction across 14,903 real declarations, see
`truncate_to_signature()`) currently sees zero use, but stays in place for
future reruns or projects where Neo4j coverage might be thinner.

### Files

- `old-judge-run/fl_statement_pull.py` - Neo4j pull, `(module, name) -> {statement, content}`, all 7 DBs
- `old-judge-run/lean_source.py` - local `.lean`-file regex fallback + signature truncation
- `old-judge-run/collect_llm_blueprint_candidates.py` - top-10 retrieval + statement enrichment
- `old-judge-run/PROMPT_llm_blueprint.md` - the approved LLM prompt (system instructions,
  per-call template, Vertex `response_schema`) - patched 2026-08-06 with the
  exclusion criteria `baselines/`'s prompts also use
- `old-judge-run/evaluate_llm_blueprint.py` - scoring/statistics functions, imported by
  `baselines/`'s evaluators; not run standalone anymore (see below)
- `old-judge-run/data/` - `fl_statements_all7proj_20260806.pkl`,
  `llm_blueprint_candidates_all7proj_20260806.jsonl` (regenerate with the two
  scripts above; both read `matching/data/*.npz`, so re-run `matching/`'s own
  data prep first if that ever changes), plus
  `llm_blueprint_verdicts_all7proj_20260806_gemini-2.5-pro.jsonl` /
  `llm_blueprint_verified_all7proj_20260806_gemini-2.5-pro.jsonl` /
  `llm_verdict_cache.json` / `llm_verify_cache.json` /
  `evaluation_summary_all7proj_20260806_gemini-2.5-pro.json` /
  `evaluation_summary_excl-localic-caratheodory_20260806_gemini-2.5-pro.json` -
  kept for the record from the retired gemini-2.5-pro stage-1/stage-2 run
  (see superseded note above); nothing regenerates these anymore. Filenames
  are labeled `_{projects}_{date}_{model}` throughout `old-judge-run/data/` (here and in
  `baselines/data/`) so runs across models/dates don't collide or
  get confused for one another.

## Candidate-ordering ablation (current pipeline)

**Cost correction (2026-08-10):** every dollar figure below that predates
this note undercounts real spend - it sums only `candidatesTokenCount`, not
the `thoughtsTokenCount` Vertex bills at the same output rate. See
[baselines/COST_AND_TIMING.md](baselines/COST_AND_TIMING.md) for corrected per-run totals, the
2026-08-10 sphere-eversion/flt/brownian-motion run's cost/timing, and the
grand total (~$200.00) across the whole effort.

Started 2026-08-06. Question: does telling the matcher LLM anything about
retrieval order or similarity score change its verdicts (precision/recall),
compared to giving it the 10 candidates with zero positional information?
Three arms, same underlying candidates, same match/no-match/partial
criteria (including the 2026-08-06 specialization/generalization/
proof-ingredient exclusion patch from `old-judge-run/PROMPT_llm_blueprint.md`) - the
only thing that varies between them is what the prompt discloses about
each candidate's rank/score:

**Scope, per user instruction 2026-08-06:** carleson, ergodic-theory, and
pfr only (1,000 rows, not all 6 non-excluded projects) - see
[Data](#data) - and `gemini-3.1-pro-preview`, the current latest Gemini
model, pinned across all three arms - see [Model](#model).

All prompts live under [baselines/prompts/](baselines/prompts/) - see that section below for
versions 2 and 3, cross-tested against version 1 on this same data.

| Arm | Prompt (version 1) | Dataset | Discloses |
|---|---|---|---|
| 1 - random | [baselines/prompts/PROMPT_llm_blueprint_random.md](baselines/prompts/PROMPT_llm_blueprint_random.md) | `baselines/data/candidates/candidates_random_carleson-ergodictheory-pfr_20260806.jsonl` | nothing - candidates actually shuffled, not just unlabeled |
| 2 - ranked | [baselines/prompts/PROMPT_llm_blueprint_ranked.md](baselines/prompts/PROMPT_llm_blueprint_ranked.md) | `baselines/data/candidates/candidates_ranked_carleson-ergodictheory-pfr_20260806.jsonl` | ordinal rank only (position 1 = most similar ... 10 = least) |
| 3 - ranked + cosine | [baselines/prompts/PROMPT_llm_blueprint_ranked_cosine.md](baselines/prompts/PROMPT_llm_blueprint_ranked_cosine.md) | `baselines/data/candidates/candidates_ranked_cosine_carleson-ergodictheory-pfr_20260806.jsonl` | ordinal rank AND the actual cosine value per candidate |

Arm 1 is a genuine change from `old-judge-run/PROMPT_llm_blueprint.md`'s original
design: that prompt sent candidates in (undisclosed) cosine-descending
order and just didn't tell the model so - meaning position could still
leak retrieval-rank information the model might pick up on even unlabeled.
Arm 1 here removes that confound by actually randomizing candidate order
per row (`baselines/build_ordering_datasets.py`, fixed seed `20260806`) as well as
saying nothing about it.

### Prompts

`baselines/prompts/` holds all nine prompt files - three match-criteria wordings
("versions"), each split into the same three ordering arms
(random/ranked/ranked+cosine) described above, all pointed at the exact
same [Data](#data) so any precision/recall difference between them is
attributable to the wording, not the candidates:

| Version | Wording source | Response shape | random | ranked | ranked+cosine |
|---|---|---|---|---|---|
| 1 | `old-judge-run/PROMPT_llm_blueprint.md`, approved 2026-08-05, patched 2026-08-06 | `{overall_verdict, missing_content_note, candidates}` | [PROMPT_llm_blueprint_random.md](baselines/prompts/PROMPT_llm_blueprint_random.md) | [PROMPT_llm_blueprint_ranked.md](baselines/prompts/PROMPT_llm_blueprint_ranked.md) | [PROMPT_llm_blueprint_ranked_cosine.md](baselines/prompts/PROMPT_llm_blueprint_ranked_cosine.md) |
| 2 | user, 2026-08-07 | same shape as version 1 | [PROMPT_v2_random.md](baselines/prompts/PROMPT_v2_random.md) | [PROMPT_v2_ranked.md](baselines/prompts/PROMPT_v2_ranked.md) | [PROMPT_v2_ranked_cosine.md](baselines/prompts/PROMPT_v2_ranked_cosine.md) |
| 3 | user, 2026-08-07 | `{verdicts: [{id, verdict: "formalizes"\|"not", reason}], formalizes: [ids]}` - no overall_verdict/complete-vs-partial concept | [PROMPT_v3_random.md](baselines/prompts/PROMPT_v3_random.md) | [PROMPT_v3_ranked.md](baselines/prompts/PROMPT_v3_ranked.md) | [PROMPT_v3_ranked_cosine.md](baselines/prompts/PROMPT_v3_ranked_cosine.md) |

**Run 2026-08-08: all six version-2/3 arms scored on `gemini-3.1-pro-preview`,
Vertex AI Batch API**, same bucket/region/batch-format convention as the
original v1 Gemini run:
- `baselines/build_batch_requests_v2v3.py` - builds the six batch request files,
  system-instruction text byte-verified against `baselines/prompts/PROMPT_v2_*.md` /
  `baselines/prompts/PROMPT_v3_*.md` before submission (see the script's own
  docstring). Writes `baselines/data/batch_requests_v2v3/batch_requests_{v2,v3}_{arm}.jsonl`.
- `baselines/submit_batch_jobs_v2v3.py` - uploads, submits all six jobs, polls to
  completion, downloads to `baselines/data/batch_output_v2v3/{version}_{arm}/`. Its
  polling loop died mid-run on a transient DNS error (`getaddrinfo failed`)
  - harmless, since the jobs themselves keep running server-side regardless
  of whether anything is polling them; `baselines/poll_and_download_v2v3.py` resumed
  polling the six already-submitted job names without resubmitting (would
  have duplicated the spend) and downloaded once all six reached
  `JOB_STATE_SUCCEEDED` (created and finished within ~3.5 minutes).
- `baselines/build_verdicts_from_batch_v2v3.py` - reshapes both versions' raw output
  into `old-judge-run/evaluate_llm_blueprint.py`'s row shape in one pass: version 2's
  response is already in that shape (written straight through); version 3's
  goes through `baselines/build_verdicts_from_v3.py`'s `reshape_verdict()` (see that
  script for exactly how it derives `overall_verdict` from the count of
  "formalizes" candidates - 0 -> `no_match`, 1 -> `complete`, 2+ ->
  `partial`, mirroring versions 1/2's buckets - and validates that the
  `formalizes` list agrees with the per-candidate verdicts before trusting
  either). Writes
  `baselines/data/verdicts/llm_blueprint_verdicts_{version}_{arm}_carleson-ergodictheory-pfr_20260808_gemini-3.1-pro-preview.jsonl`
  per version/arm.
- **2/6,000 rows failed** with the same transient "TPU device returned
  error... Op 'Decode'" serving hiccup seen in the original v1 run (one in
  v2/random, one in v3/ranked) - `baselines/retry_failed_v2v3.py` rebuilds each failed
  row's exact request via `baselines/build_batch_requests_v2v3.py`'s own
  `v2_request()`/`v3_request()` and retries synchronously; both recovered on
  the first attempt. **Zero structural violations** across all 6,000 rows
  (every response had exactly 10 candidate verdicts, and every version-3
  `formalizes` list agreed with its own per-candidate verdicts).
- **Cost: 29,027,899 input / 2,600,909 output tokens across 5,998 batch
  calls (the 2 retries billed separately at sync rates, negligible) - ~$44.63
  at the Batch API's 50%-off rate** (`gemini-3.1-pro-preview`: $2.00/$12.00
  per MTok sync). Roughly 3x the original v1 Gemini batch run's ~$14, from
  2x the calls (6,000 vs 3,000) plus a higher realized average input length
  than the pre-submission smoke-test sample suggested.
- `baselines/evaluate_prompt_versions.py` - scores all nine version×arm combinations
  (v1/v2/v3 x random/ranked/ranked_cosine, all on `gemini-3.1-pro-preview`)
  with `old-judge-run/evaluate_llm_blueprint.py`'s metrics plus
  `baselines/evaluate_ordering_ablation.py`'s retrieval-rank-aware baseline/McNemar
  helpers, and prints pairwise McNemar tests between versions within each
  arm. Writes `baselines/data/summaries/prompt_version_comparison_carleson-ergodictheory-pfr_gemini-3.1-pro-preview.json`.
- `baselines/evaluate_prompt_versions_deepdive.py` - companion script for the deeper
  metric dive requested 2026-08-08: adds the per-project
  (carleson/ergodic-theory/pfr) breakdown the script above doesn't compute,
  and repackages its bootstrap CIs / miss-mode detail / crosstabs into
  `baselines/data/summaries/prompt_version_deepdive_carleson-ergodictheory-pfr_gemini-3.1-pro-preview.json`
  for the interactive deep-dive artifact (headline tiles, Δ-vs-v1 chart,
  bootstrap-CI forest plot, per-project tables, miss-mode detail, and the
  full verdict-vs-truth crosstab grid).

**Results** (1,000 rows/arm; full numbers in the JSON summary above):

| metric | v1 | v2 | v3 |
|---|---|---|---|
| slot F1 (mean across arms) | 0.850 | 0.849 | 0.858 |
| slot recall (mean across arms) | 0.946 | 0.931 | 0.956 |
| row exact-match rate (mean across arms) | 0.790 | 0.788 | 0.793 |
| false no_match rate (mean across arms) | 0.017 | 0.033 | 0.010 |

v3 comes out slightly ahead on F1, recall, and false-no_match rate in every
arm; v2 has the best or near-best precision in every arm but the worst
recall of the three. **None of it is statistically significant**, though:
every pairwise McNemar test between versions, within each arm, comes back
below the p<0.05 threshold (chi2 all < 3.84, see the script's printed
output) - at 1,000 rows/arm, these differences aren't distinguishable from
noise. Read the version comparison as directional, not conclusive.

**2026-08-07 cheap fixes to versions 2 and 3:** per user instruction, the
majority of both prompts' wording is untouched - only one small, targeted
addition each, borrowing `old-judge-run/PROMPT_llm_blueprint.md`'s 2026-08-06
keyword-self-check patch (found via a real false-positive audit, see that
file's changelog):
- **Version 2** already substantively excludes
  generalizations/specializations/proof-ingredients/mismatched-hypothesis-strength
  - added one sentence telling the model to treat its own justification
  wording (\"a special case of\", \"a generalization of\", \"this would
  imply\", etc.) as a tell that it just violated that rule.
- **Version 3** never explicitly excluded proof-ingredient candidates -
  added one Rules bullet covering that gap plus the same keyword
  self-check, in a single addition.

Applied identically across all three arms of each version, since each
version's criteria text is meant to stay in sync across its own arms.

### Data

`baselines/build_ordering_datasets.py` reads `old-judge-run/data/llm_blueprint_candidates_all7proj_20260806.jsonl`
(the master 1,989-row collection from `old-judge-run/collect_llm_blueprint_candidates.py`),
**keeps only carleson, ergodic-theory, and pfr** (per instruction 2026-08-06
- narrowed down from an earlier draft that kept all projects but
localic-caratheodory), and writes the three dataset files above - **1,000
rows each** (180 + 602 + 218), same rows/columns, only candidate order (and
which fields the paired prompt renders) differing.

Regenerate with:
```
python baselines/build_ordering_datasets.py
```

Every candidate in all three files carries both `position` (the slot
number actually shown to the LLM - what `[N]` in the prompt template
refers to, and what a verdict's `position` is keyed back to) and
`retrieval_rank` (the ORIGINAL cosine rank, 1 = most similar, never
shuffled). For arms 2 and 3 these are always equal. For arm 1 they differ
by construction - **anything scoring arm 1's results must use
`retrieval_rank`, not `position`, wherever it needs "was this the
top-cosine candidate"** (e.g. `old-judge-run/evaluate_llm_blueprint.py`'s
`baseline_top1_cosine()` currently assumes `position == 1` is the top
cosine candidate, which is only true for arms 2/3).

`candidates_ranked_carleson-ergodictheory-pfr_20260806.jsonl` and
`candidates_ranked_cosine_carleson-ergodictheory-pfr_20260806.jsonl` are
intentionally identical in content/order - the arm-2-vs-3 difference is
entirely in which prompt template renders the `cos` field into the request
text, not in the data itself. They're kept as two separate files so each
arm's eventual call script points at its own input without needing to know
the other arm's convention.

### Model

Pinned to **`gemini-3.1-pro-preview`** across all three arms, per user
instruction 2026-08-06 ("the latest model"). Verified 2026-08-06 via
Google's own docs/blog (not assumed from training knowledge, which
predates this model): Public Preview, released 2026-02-19, 1M-token input
context, $2.00/1M input tokens and $12.00/1M output tokens (prompts up to
200k tokens) - noticeably pricier per token than `gemini-2.5-pro`'s
$1.25/$10.00. Two real risks worth knowing before approving, not reasons to
override the choice:
- **It's Preview, not GA.** Google's own pricing page states preview
  models "may change before becoming stable and may have more restrictive
  rate limits." Confirmed 2026-08-06 by smoke test: this project gets 404
  NOT_FOUND for `gemini-3.1-pro-preview` in `us-central1` (and
  `us-east4`/`us-east5`) - not an allowlist problem, the model just isn't
  served in those regions yet for this project. It IS available at the
  `global` endpoint, which is what `baselines/submit_batch_jobs.py` actually uses
  (`MODEL_LOCATION = "global"`, independent of the bucket's
  `GOOGLE_CLOUD_LOCATION`) - verified both with a trivial prompt and with
  this ablation's real system instructions/schema before submitting the
  full run.
- Same model must be used for all three arms (already true here) so a
  precision difference between arms can't be confounded with "one arm
  happened to run on a different/better model."

### Cost optimization (investigated 2026-08-06, before requesting approval to run)

**Context caching (explicit or implicit) does not apply here - not skipped,
verified inapplicable.** Both caching modes share the same hard minimum:
2,048 input tokens for the cacheable/repeated portion (confirmed via
Google's official context-caching docs and sample notebook). The only
content genuinely invariant across every call in an arm is the system
instruction, and it measures ~1,055 tokens (4,221 characters) - under half
the minimum. Vertex will refuse to create an explicit cache that small, and
implicit (automatic) caching simply won't trigger for a repeated prefix
that short either. Padding the system prompt with unrelated filler just to
clear 2,048 tokens would be padding for its own sake, which directly
conflicts with "keeping the integrity of the prompt" - so caching is not
implemented here, on purpose, because it wouldn't do anything useful at
this prompt's actual size.

**Real lever found instead: Vertex AI Batch API - flat 50% off input AND
output tokens**, confirmed to support `gemini-3.1-pro-preview`, with no
minimum-token requirement and zero prompt changes needed. Tradeoff:
asynchronous (Google states up to ~24h turnaround, fine for this
offline-analysis use case - nothing here is time-sensitive). User decided
2026-08-06: use Batch API, with a new GCS bucket created for it (a grep of
this entire repo found no existing bucket already configured).

**Estimated cost, computed from the actual 1,000-row/3-project dataset**
(~3,348 tokens/call for arms 1-2, ~3,378 for arm 3, ~220 output tokens/call,
3,000 calls total):
- Synchronous (no batch): ~$28
- **Batch API (50% off) - the chosen path: ~$14**

**Batch pipeline built and run 2026-08-06:**
- `baselines/build_batch_requests.py` - reads the three `baselines/data/candidates/candidates_*.jsonl`
  files, embeds each arm's system instructions (factored into one
  `SHARED_BODY` shared by all three, per-arm `INTROS` for the part that
  differs - kept in sync with the three `.md` files by construction, not
  by hand-copying three times), and writes
  `baselines/data/batch_requests/batch_requests_{random,ranked,ranked_cosine}.jsonl`
  in Vertex's raw batch request format (`{"id": ..., "request": {...}}`,
  camelCase `systemInstruction`/`generationConfig`/`responseSchema` -
  confirmed against Google's own sample file, NOT the Python SDK's
  snake_case kwargs, which don't apply to batch input files). 1,000
  requests per arm, verified structurally correct (10 candidate lines
  each, shared body byte-identical across all three arms, correct field
  casing).
- `baselines/submit_batch_jobs.py` - created bucket `gs://brcl-cstm-r-seas-cs-alpha-llm-ordering-ablation`
  (`us-central1`, 30-day auto-delete lifecycle), uploaded the three
  `batch_requests_*.jsonl` files, and submitted all three
  `client.batches.create()` calls at `MODEL_LOCATION = "global"` (see
  Model section above) with the `PROMPT_VERSION` values from the
  cache-isolation section below baked into each request's `id`.

**Pre-submission checks, all passed:** a synchronous smoke test with this
ablation's actual system instructions/schema against `gemini-3.1-pro-preview`
(got a structurally valid, and in that test case correct, verdict), then a
real tiny 3-row batch job to confirm the Batch API itself accepts
`global` and completes bucket-create/upload/submit end to end, before
committing the full run.

**Jobs submitted 2026-08-06 - all SUCCEEDED (much faster than the ~24h
Google quotes; done within minutes for a job this size):**
- random: `projects/28872597048/locations/global/batchPredictionJobs/5030655748825153536`
- ranked: `projects/28872597048/locations/global/batchPredictionJobs/531559721082028032`
- ranked_cosine: `projects/28872597048/locations/global/batchPredictionJobs/6183577253432000512`

Downloaded from `gs://brcl-cstm-r-seas-cs-alpha-llm-ordering-ablation/output/{arm}/`
to `baselines/data/batch_output/predictions_{arm}.jsonl`. **35/3,000 rows (1.2%)
failed** with the same transient Google-side infra error on all 35
("TPU device returned error... Failed while executing Op 'Decode'" - a
serving hiccup, not a request-format problem: every failure has the
identical generic message, scattered across all three arms) - 15 in
random, 13 in ranked, 7 in ranked_cosine.

**`baselines/retry_failed_rows.py`** retried exactly those 35 rows synchronously
against the SAME model/location (`gemini-3.1-pro-preview` at `global`) so
no arm ends up mixing models - all 35 recovered on the first attempt, 0
still failing. Writes `baselines/data/batch_output/predictions_{arm}_patched.jsonl`
per arm (the original 1,000 rows with the 35 formerly-failed ones filled
in) - **these `_patched.jsonl` files, not the original
`predictions_{arm}.jsonl`, are the complete dataset to score**: all three
now have 1,000/1,000 schema-valid rows, verified by parsing every row's
response JSON and checking it has `overall_verdict` + 10 candidate
entries.

### Before running: cache-isolation is not optional, it's a correctness bug otherwise

**Found in 2026-08-06 pre-flight review, not yet exercised because no call
script exists yet.** `old-judge-run/call_llm_blueprint_judge.py` (removed 2026-08-07 as
superseded - see [Cleanup](#cleanup-2026-08-07) - but its cache-key logic is
what this section is warning about)'s cache key was
`sha256(PROMPT_VERSION, model, nl_text, candidate_statements_in_list_order)`
- it did NOT hash the system-instruction text itself. Arms 2 and 3
(`candidates_ranked_carleson-ergodictheory-pfr_20260806.jsonl` /
`candidates_ranked_cosine_carleson-ergodictheory-pfr_20260806.jsonl`) keep the
EXACT same candidate order as the original 1,989-row run that produced
`old-judge-run/data/llm_blueprint_verdicts_all7proj_20260806_gemini-2.5-pro.jsonl` - same
`nl_text`, same statements, same sequence. If a call script for those two arms
reused `PROMPT_VERSION = "v1"` and read/wrote `old-judge-run/data/llm_verdict_cache.json`,
every row will silently cache-HIT against the ORIGINAL run's verdicts -
returning the old unpatched, no-rank-disclosure prompt's answers relabeled
as this arm's result, without an error or any visible sign anything's
wrong. (Arm 1 is not exposed to this specific collision - shuffling already
changes the candidate-statement sequence and thus the hash - but give it
its own cache file too, for the same reason and for audit symmetry.)

Required before writing/running any call script:
- A distinct `PROMPT_VERSION` per arm, e.g. `"ordering-random-v1"`,
  `"ordering-ranked-v1"`, `"ordering-ranked-cosine-v1"` - never reuse `"v1"`.
- A distinct cache file per arm, e.g. `baselines/data/llm_verdict_cache_random.json`,
  `baselines/data/llm_verdict_cache_ranked.json`, `baselines/data/llm_verdict_cache_ranked_cosine.json`
  - never point any of them at `old-judge-run/data/llm_verdict_cache.json`.
- `gemini-3.1-pro-preview` pinned across all three arms - see [Model](#model).

### Analysis (complete for both models)

Both the Gemini and claude-opus-5 runs (see next section) are fully reshaped
and scored:

- `baselines/build_verdicts_from_opus5.py` (opus5; the Gemini equivalent,
  `baselines/build_verdicts_from_batch.py`, already did its job and was removed - see
  [Cleanup](#cleanup-2026-08-07)) reshapes each arm's raw predictions into the
  row shape `old-judge-run/evaluate_llm_blueprint.py` expects, joining back to
  `baselines/data/candidates/candidates_{arm}_carleson-ergodictheory-pfr_20260806.jsonl` via the
  `id` field (`arm|prompt_version|project|nl_id`) for
  `true_fl_idx`/`retrieval_rank`/etc. Gemini's reshaped output is
  `baselines/data/verdicts/llm_blueprint_verdicts_{arm}_carleson-ergodictheory-pfr_20260806_gemini-3.1-pro-preview.jsonl`;
  opus5's is
  `baselines/data/verdicts/llm_blueprint_verdicts_{arm}_carleson-ergodictheory-pfr_20260807_claude-opus-5-max.jsonl`.
- `baselines/evaluate_ordering_ablation.py` (Gemini) / `baselines/evaluate_ordering_ablation_opus5.py`
  (opus5) score each arm and compare all three side by side - the opus5
  version also imports the Gemini one for its shared retrieval-rank-aware
  baseline/McNemar helpers and prints a cross-model comparison table against
  `baselines/data/summaries/ordering_ablation_summary_carleson-ergodictheory-pfr_20260806_gemini-3.1-pro-preview.json`
  when it exists. Writes that file (Gemini) /
  `baselines/data/summaries/ordering_ablation_summary_carleson-ergodictheory-pfr_20260807_claude-opus-5-max.json`
  (opus5) respectively.

See [Second model rerun](#second-model-rerun-claude-opus-5-effortmax-2026-08-07)
below for the opus5 numbers and cross-model comparison.

### Second model rerun: claude-opus-5, effort="max" (2026-08-07)

Per user instruction 2026-08-07: reran all three arms (same 1,000
rows/arm, same prompts, same criteria) on `claude-opus-5` via Vertex AI
instead of `gemini-3.1-pro-preview`, at `output_config.effort="max"`.

**Vertex AI's Batch API does not support Anthropic models (Gemini only)**
- confirmed against `shared/platform-availability.md` before starting, so
this run is synchronous (`AnthropicVertex.messages.create`, no batch
discount), not the Batch API path the Gemini arms used.

**Region:** only the `global` Vertex location has quota for
`anthropic-claude-opus-5` on this project - `us-central1` and `us-east5`
both returned `RESOURCE_EXHAUSTED` (zero quota) on the very first call,
confirmed via smoke test before writing the real call script.

**Cost, measured from a 30-call pilot (10 aligned rows x 3 arms) before
committing to the full run**, then the actual full-run totals:
- Pilot: 30 calls, $1.72, 0 errors - used to extrapolate ~$172-190 for the
  full 3,000-call run before requesting approval to proceed.
- Actual full run: 3,000 calls, **22,932,568 input / 2,880,325 output
  tokens (of which ~1.93M were thinking tokens at effort="max"), ~$186.67**
  total at Anthropic's first-party rate ($5/$25 per MTok - Vertex's
  `global` endpoint may carry a small additional premium, not confirmed).
  This is roughly 13x the Gemini batch run's ~$14, driven almost entirely
  by thinking-token volume at `effort="max"` (Anthropic's own migration
  guidance notes `high`/`xhigh` are often nearly as strong at a fraction
  of the cost - not used here per explicit user instruction to match
  "max").
- 0/3,000 calls failed on request-format grounds. 6 rows in the
  `ranked_cosine` arm hit a transient DNS resolution error
  (`oauth2.googleapis.com`) during the run; `baselines/retry_failed_opus5.py`
  retried exactly those 6 synchronously and all 6 succeeded on the first
  attempt - mirrors `baselines/retry_failed_rows.py`'s pattern for the Gemini run's
  35 failures.

**Cache isolation:** own `PROMPT_VERSION` per arm
(`ordering-{arm}-opus5-max-v1`) and own cache files under
`baselines/data/opus5_max_cache/`, distinct from every other call script's version
string and cache file - same rationale as the cache-isolation section
above, extended to a third model.

**Scripts:**
- `baselines/call_opus5_max.py` - the call script (system/user-turn text copied
  verbatim from the now-removed `baselines/build_batch_requests.py`'s
  `SHARED_BODY`/`INTROS` - see [Cleanup](#cleanup-2026-08-07) below).
  Concurrent (`ThreadPoolExecutor`, 6 workers), retries transient errors with
  backoff, caches every result keyed by `arm|prompt_version|project|nl_id`.
  `--pilot N` runs only the first N rows per arm for cheap dry runs.
- `baselines/retry_failed_opus5.py` - retries whatever rows have `error != null` in
  `predictions_{arm}.jsonl` and writes `predictions_{arm}_patched.jsonl`.
- `baselines/retry_structural_opus5.py` - re-queries the rare row whose verdict violates
  the hard 10-candidates constraint (found 2/3,000 rows this way, both in
  `random`, both missing position 9 - the response schema doesn't set
  `minItems=10`, so the model can, rarely, emit fewer without a schema
  error). Patches `predictions_{arm}_patched.jsonl` in place.
- `baselines/build_verdicts_from_opus5.py` - reshapes opus5's output into
  `old-judge-run/evaluate_llm_blueprint.py`'s row shape (see
  [Analysis](#analysis-complete-for-both-models) above).

**Output - complete, 1,000/1,000 rows per arm, 0 errors, stored separately
from the Gemini run** (not mixed into `baselines/data/batch_output/`):
- `baselines/data/opus5_max_output/predictions_random.jsonl`
- `baselines/data/opus5_max_output/predictions_ranked.jsonl`
- `baselines/data/opus5_max_output/predictions_ranked_cosine_patched.jsonl` (the
  complete file - `predictions_ranked_cosine.jsonl` still has the 6
  original failures; use `_patched` for scoring, same convention as the
  Gemini run's `_patched.jsonl` files)

Each row's shape: `{id, project, nl_id, true_fl_idx, verdict, usage,
stop_reason, error}` - `verdict` is the parsed
`{overall_verdict, missing_content_note, candidates}` object (already
JSON-parsed, unlike Vertex's raw Gemini batch-output rows which need an
extra `json.loads()`). Reshaped via `baselines/build_verdicts_from_opus5.py` and scored
via `baselines/evaluate_ordering_ablation_opus5.py` - see
[Analysis](#analysis-complete-for-both-models) above for both models' final
numbers, in
`baselines/data/summaries/ordering_ablation_summary_carleson-ergodictheory-pfr_20260806_gemini-3.1-pro-preview.json`
(Gemini) and
`baselines/data/summaries/ordering_ablation_summary_carleson-ergodictheory-pfr_20260807_claude-opus-5-max.json`
(opus5).

### Third model configuration: claude-opus-5, effort="high", prompt v3 only, ranked_cosine arm, all seven projects (2026-08-09)

Per user request: check whether `effort="high"` gets comparable quality to
[run 3's](#second-model-rerun-claude-opus-5-effortmax-2026-08-07) `effort="max"`
for less spend, using the already-strongest prompt (v3) and the already-
strongest ordering arm (ranked_cosine, the only arm that discloses both rank
and raw cosine).

**`baselines/call_v3_opus5.py`** - same system/user-turn text as the Gemini v3 run
(imports directly from `baselines/build_batch_requests_v2v3.py`, so this is
byte-identical wording to `gemini-3.1-pro-preview`'s already-scored v3
result), called against `claude-opus-5` via `AnthropicVertex` at
`output_config.effort="high"` (the script's default; `--effort` is
overridable for future comparisons). Own `PROMPT_VERSION` per arm/effort
(`v3-{arm}-opus5-{effort}-v1`) and own cache dir
(`baselines/data/opus5_v3_cache/`), distinct from every other call script - same
cache-isolation rationale as [above](#before-running-cache-isolation-is-not-optional-its-a-correctness-bug-otherwise).

**Two stages, run in this order:**
1. **Pilot (carleson only, 180 rows)** - a cheap sanity check before
   committing to the full run: `python baselines/call_v3_opus5.py --arm ranked_cosine
   --project carleson` followed by `baselines/evaluate_v3_opus5_vs_gemini.py`, which
   benchmarks opus5's carleson-only output directly against the existing
   Gemini v3/ranked_cosine result on the same 180 rows. Written to
   `baselines/data/summaries/v3_opus5_vs_gemini_carleson_ranked_cosine_high.json`:
   opus5 (`effort="high"`) came out slightly ahead on recall (0.977 vs
   0.942) and exact-match rate (0.867 vs its own baseline), Gemini slightly
   ahead on precision (0.885 vs 0.844) - close enough on this one project to
   justify the full run.
2. **Full run, all 7 projects (1,989 rows), ranked_cosine arm only** -
   `python baselines/call_v3_opus5.py --arm ranked_cosine --scope all7proj` reads
   `baselines/data/candidates/candidates_ranked_cosine_all7proj_20260809.jsonl` (built
   by `baselines/build_ordering_datasets.py --scope all7proj`, **all 7 projects,
   including localic-caratheodory** - a different, wider scope than run 2's
   6-project ablation, which excludes it per the 2026-08-06 narrowing
   decision; the script's own docstring says the pilot was "before deciding
   whether to run claude-opus-5 across all 6 projects" but the run that
   actually shipped is the 7-project `all7proj` scope, not 6 - worth knowing
   before comparing this run's numbers against run 2's). Writes
   `baselines/data/opus5_v3_output/predictions_v3_ranked_cosine_high_all7proj.jsonl`.

**Scored by `baselines/evaluate_v3_opus5_all7proj.py`** into
`baselines/data/summaries/v3_opus5_all7proj_ranked_cosine_high.json` - **no Gemini
comparison at this scope** (Gemini has never been run on the all7proj
scope for v3; only the carleson-only pilot above and the 6-project/3-project
comparisons in run 2 exist):

| metric | value |
|---|---:|
| rows | 1,989 |
| slot precision | 0.696 |
| slot recall | 0.956 |
| slot F1 | 0.805 |
| row exact-match rate | 0.788 |
| false no_match rate | 0.006 |

**Cost: 0/1,989 rows failed. 11,425,037 input / 1,678,357 output tokens (of
which 627,579 were thinking tokens at effort="high") - ~$99.08** at
Anthropic's first-party rate ($5/$25 per MTok). For comparison, run 3's
1,000-row, 3-arm `effort="max"` rerun cost ~$186.67 for 3,000 calls (~$0.062/
call); this run's ~$99.08 for 1,989 calls is ~$0.050/call - `effort="high"`
does come in cheaper per call here, though the two runs differ in prompt
version, arm count, and project scope, so this isn't a clean apples-to-
apples effort comparison beyond the carleson pilot above.

### Extending the Gemini ablation to six projects: sphere-eversion, flt, brownian-motion (2026-08-10)

Per user instruction 2026-08-10: extend [run 2](#prompts)'s v1/v2/v3 x
random/ranked/ranked_cosine grid (previously carleson + ergodic-theory + pfr
only) to sphere-eversion, flt, and brownian-motion - the 3 of the remaining 4
all7proj projects that aren't excluded (localic-caratheodory stays out, per
the original 2026-08-06 narrowing decision - so this is still a 6-project
scope overall, not all 7).

**Pipeline, mirroring the original run's scripts one-for-one at this new
scope** (`baselines/build_ordering_datasets.py --scope restproj` already produced the
932-row-total candidate datasets: 78 sphere-eversion + 255 flt + 599
brownian-motion):
- `baselines/build_batch_requests_restproj.py` - builds all **nine** version x arm
  batch request files in one pass (v2/v3's request builders imported
  directly from `baselines/build_batch_requests_v2v3.py`; v1's copied verbatim from
  `baselines/prompts/PROMPT_llm_blueprint_*.md`) - unlike the original run, which
  split v1 (2026-08-06) and v2/v3 (2026-08-08) across two separate scripts
  and submissions.
- `baselines/submit_batch_jobs_restproj.py` - uploads, submits all nine jobs under a
  new `restproj/` prefix in the same GCS bucket the original v1 run created,
  polls to completion, downloads to
  `baselines/data/batch_output_restproj/{version}_{arm}/`. Found and fixed a real
  polling bug during this run (comparing `job.state`'s stringified value
  against bare-string terminal states, when the installed `google-genai`
  version stringifies it with a `JobState.` class-name prefix - the poll
  loop spun forever even after all nine jobs had already succeeded
  server-side; no cost impact, see `baselines/COST_AND_TIMING.md` for the full
  writeup).
- `baselines/retry_failed_restproj.py` - **not needed this run**: 0/8,388 rows failed
  (zero retries, unlike the original run's 35/3,000 and 2/5,998 transient
  failures).
- `baselines/build_verdicts_from_batch_restproj.py` - reshapes all nine combinations'
  raw output into `old-judge-run/evaluate_llm_blueprint.py`'s row shape, same v1/v2-
  passthrough vs v3-`reshape_verdict()` split as `baselines/build_verdicts_from_batch_v2v3.py`.
  Writes `baselines/data/verdicts/llm_blueprint_verdicts_{version}_{arm}_sphereeversion-flt-brownianmotion_20260810_gemini-3.1-pro-preview.jsonl`.
- `baselines/evaluate_prompt_versions_restproj.py` / `baselines/evaluate_prompt_versions_deepdive_restproj.py` -
  restproj-only cross-version comparison and per-project deep-dive, structurally
  identical to the originals at the new scope.

**Cost: 8,388 calls, 0 failures, ~$88.48** (26,788,074 input / 3,229,825
output / 7,051,732 thinking tokens) - see `baselines/COST_AND_TIMING.md` for the
per-version/arm breakdown and timing (9 batch jobs, submit-to-all-succeeded
in 10m 41s).

**Combined six-project results** - `baselines/evaluate_prompt_versions_combined6proj.py`
concatenates both scopes' verdict rows per version x arm (1,000 + 932 =
1,932 rows/arm) and recomputes every metric from that union directly (not a
weighted average of the two runs' already-computed metrics, which would be
wrong for ratios/CIs). Writes
`baselines/data/summaries/prompt_version_deepdive_all6proj-excl-localiccaratheodory_gemini-3.1-pro-preview.json`,
which also feeds `baselines/data/summaries/DATA_blob_all6proj.json` for the metric-deep-dive artifact:

| metric (mean across 3 arms) | v1 | v2 | v3 |
|---|---:|---:|---:|
| slot F1 | 0.806 | 0.807 | 0.817 |
| slot recall | 0.933 | 0.913 | 0.950 |
| row exact-match rate | 0.790 | 0.790 | 0.796 |
| false no_match rate | 0.026 | 0.045 | 0.012 |

Same directional pattern as the original 3-project-only Results table above
(v3 ahead on F1/recall/false-no_match, v2 best on precision but worst
recall) - now backed by 1,932 rows/arm instead of 1,000.

**Retrieval-stage plots** (not LLM-judging output, but built from the same
6-project candidate data, per user instruction 2026-08-10): `baselines/plot_true_pair_cosine_bins.py`
and `baselines/plot_true_pair_cosine_bins_grouped.py` chart ground-truth-pair cosine
similarity by bin, one panel per project and grouped-aggregate respectively;
`baselines/plot_true_vs_false_cosine_bins.py` adds the false/non-match candidate
distribution alongside the true-pair one for direct comparison. All three
read `baselines/data/candidates/candidates_ranked_cosine_all7proj_20260809.jsonl` and
write to `baselines/data/figures/`. **All exclude localic-caratheodory** (6 projects),
consistent with this section's scope, not run 4's 7-project scope above.

### Cleanup (2026-08-07)

Once the claude-opus-5 rerun validated the patched prompt, the following
one-time Gemini Batch API scripts were removed - each had already produced
its output (now sitting in `baselines/data/`) and nothing left in this pipeline calls
them anymore:

- `baselines/build_batch_requests.py` - built the raw Vertex batch request files
- `baselines/submit_batch_jobs.py` - created the GCS bucket and submitted the three
  batch jobs (a one-time paid API action, not something to rerun)
- `baselines/retry_failed_rows.py` - retried the 35/3,000 transiently-failed Gemini rows
- `baselines/build_verdicts_from_batch.py` - reshaped the Gemini batch output (its
  result,
  `baselines/data/verdicts/llm_blueprint_verdicts_{arm}_carleson-ergodictheory-pfr_20260806_gemini-3.1-pro-preview.jsonl`,
  stays)

`baselines/evaluate_ordering_ablation.py` (the Gemini scorer) was **kept** - it's still
imported by `baselines/evaluate_ordering_ablation_opus5.py` for the shared
retrieval-rank-aware baseline/McNemar helpers, and its
`baselines/data/summaries/ordering_ablation_summary_carleson-ergodictheory-pfr_20260806_gemini-3.1-pro-preview.json`
output powers the cross-model comparison table. The original gemini-2.5-pro
judge+verify scripts (`old-judge-run/call_llm_blueprint_judge.py`, `old-judge-run/call_llm_judge_verify.py`,
`old-judge-run/PROMPT_llm_judge_verify.md`) were also removed as superseded - see
[Original judge run](#original-judge-run-superseded-2026-08-07).

### Data file naming (2026-08-07, subfolders added 2026-08-08)

Every non-model-run-scoped file under `baselines/data/` is suffixed
`_{projects}_{date}_{model}` before its extension, e.g.
`llm_blueprint_verdicts_random_carleson-ergodictheory-pfr_20260807_claude-opus-5-max.jsonl`.
`{date}` is when that model actually ran (`20260806` Gemini, `20260807`
opus5), not when the file was reshaped/scored. The candidate datasets
(`candidates_{arm}_carleson-ergodictheory-pfr_20260806.jsonl`) have no model
suffix since they're pre-LLM retrieval output.

`baselines/data/` is organized into subfolders by file category, not left flat:
- `candidates/` - `baselines/build_ordering_datasets.py`'s three per-arm input datasets
  (read by every downstream build/call/retry script)
- `verdicts/` - every reshaped `llm_blueprint_verdicts_*.jsonl` file, across
  all versions/arms/models/dates
- `summaries/` - every scored/aggregated output: `ordering_ablation_summary_*.json`,
  `prompt_version_comparison_*.json`, `prompt_version_deepdive_*.json`, plus
  the two ad hoc sanity-check files below
- `logs/` - `poll_v2v3_log.txt` / `submit_v2v3_log.txt` (shell-redirected
  console output from the v2/v3 submission run, not written by the scripts
  themselves)
- `batch_output/`, `batch_output_v2v3/`, `batch_requests/`, `batch_requests_v2v3/`,
  `opus5_max_cache/`, `opus5_max_output/` - unchanged; each name already scopes
  its contents to one run/model unambiguously, so these were left flat rather
  than nested a level deeper

`evaluation_summary_random-arm-adhoc-check_carleson-ergodictheory-pfr_20260806_gemini-3.1-pro-preview.json`
and `full_report_ranked_vs_random_carleson-ergodictheory-pfr_20260806_gemini-3.1-pro-preview.txt`
(both now under `summaries/`) are ad hoc single-arm sanity checks run directly against
`old-judge-run/evaluate_llm_blueprint.py` before `baselines/evaluate_ordering_ablation.py` existed
(the `random` arm's numbers there use the retrieval-rank-unaware
`position == 1` baseline, so treat them as superseded by
`baselines/evaluate_ordering_ablation.py`'s output, not as a second source of truth).
