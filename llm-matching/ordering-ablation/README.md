# Candidate-ordering ablation

Started 2026-08-06. Question: does telling the matcher LLM anything about
retrieval order or similarity score change its verdicts (precision/recall),
compared to giving it the 10 candidates with zero positional information?
Three arms, same underlying candidates, same match/no-match/partial
criteria (including the 2026-08-06 specialization/generalization/
proof-ingredient exclusion patch from `../PROMPT_llm_blueprint.md`) - the
only thing that varies between them is what the prompt discloses about
each candidate's rank/score:

**Scope, per user instruction 2026-08-06:** carleson, ergodic-theory, and
pfr only (1,000 rows, not all 6 non-excluded projects) - see
[Data](#data) - and `gemini-3.1-pro-preview`, the current latest Gemini
model, pinned across all three arms - see [Model](#model).

| Arm | Prompt | Dataset | Discloses |
|---|---|---|---|
| 1 - random | [PROMPT_llm_blueprint_random.md](PROMPT_llm_blueprint_random.md) | `data/candidates_random.jsonl` | nothing - candidates actually shuffled, not just unlabeled |
| 2 - ranked | [PROMPT_llm_blueprint_ranked.md](PROMPT_llm_blueprint_ranked.md) | `data/candidates_ranked.jsonl` | ordinal rank only (position 1 = most similar ... 10 = least) |
| 3 - ranked + cosine | [PROMPT_llm_blueprint_ranked_cosine.md](PROMPT_llm_blueprint_ranked_cosine.md) | `data/candidates_ranked_cosine.jsonl` | ordinal rank AND the actual cosine value per candidate |

Arm 1 is a genuine change from `../PROMPT_llm_blueprint.md`'s original
design: that prompt sent candidates in (undisclosed) cosine-descending
order and just didn't tell the model so - meaning position could still
leak retrieval-rank information the model might pick up on even unlabeled.
Arm 1 here removes that confound by actually randomizing candidate order
per row (`build_ordering_datasets.py`, fixed seed `20260806`) as well as
saying nothing about it.

## Data

`build_ordering_datasets.py` reads `../data/llm_blueprint_candidates.jsonl`
(the master 1,989-row collection from `../collect_llm_blueprint_candidates.py`),
**keeps only carleson, ergodic-theory, and pfr** (per instruction 2026-08-06
- narrowed down from an earlier draft that kept all projects but
localic-caratheodory), and writes the three dataset files above - **1,000
rows each** (180 + 602 + 218), same rows/columns, only candidate order (and
which fields the paired prompt renders) differing.

Regenerate with:
```
python build_ordering_datasets.py
```

Every candidate in all three files carries both `position` (the slot
number actually shown to the LLM - what `[N]` in the prompt template
refers to, and what a verdict's `position` is keyed back to) and
`retrieval_rank` (the ORIGINAL cosine rank, 1 = most similar, never
shuffled). For arms 2 and 3 these are always equal. For arm 1 they differ
by construction - **anything scoring arm 1's results must use
`retrieval_rank`, not `position`, wherever it needs "was this the
top-cosine candidate"** (e.g. `evaluate_llm_blueprint.py`'s
`baseline_top1_cosine()` currently assumes `position == 1` is the top
cosine candidate, which is only true for arms 2/3).

`candidates_ranked.jsonl` and `candidates_ranked_cosine.jsonl` are
intentionally identical in content/order - the arm-2-vs-3 difference is
entirely in which prompt template renders the `cos` field into the request
text, not in the data itself. They're kept as two separate files so each
arm's eventual call script points at its own input without needing to know
the other arm's convention.

## Model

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
  rate limits," and some Gemini 3.x variants have needed an explicit
  allowlist request on a given Vertex AI project before they'd serve
  traffic at all. Worth sending one test row through before committing to
  a 3,000-call run, in case this project needs allowlisting first.
- Same model must be used for all three arms (already true here) so a
  precision difference between arms can't be confounded with "one arm
  happened to run on a different/better model."

## Cost optimization (investigated 2026-08-06, before requesting approval to run)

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

**Batch pipeline built 2026-08-06, validated locally, blocked on gcloud
auth:**
- `build_batch_requests.py` - reads the three `data/candidates_*.jsonl`
  files, embeds each arm's system instructions (factored into one
  `SHARED_BODY` shared by all three, per-arm `INTROS` for the part that
  differs - kept in sync with the three `.md` files by construction, not
  by hand-copying three times), and writes
  `data/batch_requests/batch_requests_{random,ranked,ranked_cosine}.jsonl`
  in Vertex's raw batch request format (`{"id": ..., "request": {...}}`,
  camelCase `systemInstruction`/`generationConfig`/`responseSchema` -
  confirmed against Google's own sample file, NOT the Python SDK's
  snake_case kwargs, which don't apply to batch input files). Fully local,
  no GCP calls - already run, 1,000 requests per arm verified structurally
  correct (10 candidate lines each, shared body byte-identical across all
  three arms, correct field casing).
- `submit_batch_jobs.py` - creates `BUCKET_NAME` (a bucket name is chosen
  in the script, `brcl-cstm-r-seas-cs-alpha-llm-ordering-ablation` - change
  it first if you'd rather use a different/existing bucket) with a 30-day
  auto-delete lifecycle rule if it doesn't exist, uploads the three
  `batch_requests_*.jsonl` files, and submits all three
  `client.batches.create()` calls with `PROMPT_VERSION` values matching
  the cache-isolation requirement below. `--dry-run` prints the planned
  GCS paths with no API calls - already run successfully. **The real run
  is blocked**: `gcloud storage buckets list` failed with "Reauthentication
  failed... cannot prompt during non-interactive execution" for
  `bmcheung@g.ucla.edu` - needs a fresh interactive `gcloud auth login`
  before `python submit_batch_jobs.py` (without `--dry-run`) can actually
  create the bucket/upload/submit. `google-cloud-storage` was missing from
  the Python environment and has been installed.

## Before running: cache-isolation is not optional, it's a correctness bug otherwise

**Found in 2026-08-06 pre-flight review, not yet exercised because no call
script exists yet.** `../call_llm_blueprint_judge.py`'s cache key is
`sha256(PROMPT_VERSION, model, nl_text, candidate_statements_in_list_order)`
- it does NOT hash the system-instruction text itself. Arms 2 and 3
(`candidates_ranked.jsonl` / `candidates_ranked_cosine.jsonl`) keep the
EXACT same candidate order as the original 1,989-row run that produced
`../data/llm_blueprint_verdicts.jsonl` - same `nl_text`, same statements,
same sequence. If a call script for those two arms reuses
`PROMPT_VERSION = "v1"` and reads/writes `../data/llm_verdict_cache.json`,
every row will silently cache-HIT against the ORIGINAL run's verdicts -
returning the old unpatched, no-rank-disclosure prompt's answers relabeled
as this arm's result, without an error or any visible sign anything's
wrong. (Arm 1 is not exposed to this specific collision - shuffling already
changes the candidate-statement sequence and thus the hash - but give it
its own cache file too, for the same reason and for audit symmetry.)

Required before writing/running any call script:
- A distinct `PROMPT_VERSION` per arm, e.g. `"ordering-random-v1"`,
  `"ordering-ranked-v1"`, `"ordering-ranked-cosine-v1"` - never reuse `"v1"`.
- A distinct cache file per arm, e.g. `data/llm_verdict_cache_random.json`,
  `data/llm_verdict_cache_ranked.json`, `data/llm_verdict_cache_ranked_cosine.json`
  - never point any of them at `../data/llm_verdict_cache.json`.
- `gemini-3.1-pro-preview` pinned across all three arms - see [Model](#model).

## Not yet done

Everything up through "submit the batch jobs" is built and locally
validated - no Gemini calls have been made for any of the three arms yet
because the submission step itself is blocked on `gcloud` reauth (see
above). Once that's fixed:

1. `python submit_batch_jobs.py` - creates the bucket, uploads the three
   input files, submits all three batch jobs, prints their job names.
   Consider sending one row through synchronously first as a smoke test
   (see the Model section's allowlist-risk note) before committing the
   full ~$14 job, since a preview model or a malformed request wouldn't be
   caught until the batch completes otherwise.
2. Wait for the jobs to finish (up to ~24h), then fetch
   `gs://<bucket>/output/{arm}/` and reshape each arm's output back into
   the `llm_blueprint_verdicts.jsonl` shape `evaluate_llm_blueprint.py`
   expects (not yet written - the batch output's `id` field round-trips
   `arm|prompt_version|project|nl_id`, which is what makes this join
   possible).
3. Score each arm with `../evaluate_llm_blueprint.py` (or a copy patched to
   use `retrieval_rank` per the note above for arm 1) and compare
   precision/recall/F1 across the three to see whether disclosing
   order/score actually helps, hurts, or does nothing.
