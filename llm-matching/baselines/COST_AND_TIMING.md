# Cost and running time - all `gemini-3.1-pro-preview` prompt-comparison runs

Consolidates the token cost and wall-clock time of every Vertex AI Batch API
run behind `prompt_version_comparison_*` / `prompt_version_deepdive_*` (the
data the metric-deep-dive artifact renders), across both project scopes -
carleson/ergodic-theory/pfr (2026-08-06/08) and sphere-eversion/flt/
brownian-motion (2026-08-10). Per user instruction 2026-08-10 ("document
the token cost and running time ... combine it into one file").

## Correction to the previously-documented costs

**README.md's `~$14` (v1) and `~$44.63` (v2/v3) cost figures for the first
run undercount the real spend** - they only summed `candidatesTokenCount`
(the visible completion text) and omitted `thoughtsTokenCount` (thinking
tokens), which Vertex bills at the same output-token rate. Recomputed
directly from the raw batch output's `usageMetadata` (both fields are
present and additive - `totalTokenCount == promptTokenCount +
candidatesTokenCount + thoughtsTokenCount`, checked on real rows before
trusting this), the corrected totals are meaningfully higher:

| run | as previously documented | corrected (includes thinking tokens) |
|---|---:|---:|
| v1, 3proj (2026-08-06) | ~$14 *(pre-run estimate, never corrected to actual)* | **$37.01** |
| v2+v3, 3proj (2026-08-08) | $44.63 *(measured, but candidates-only)* | **$74.49** |

This run's own pre-submission pilot made the identical mistake - the
$40-50 estimate given for approval before submitting also only sampled
`candidatesTokenCount`. The actual cost came in at $88.48 (below),
consistent with the ~2x underestimate pattern seen in the correction above.

## Per-run token cost (Vertex Batch API, 50%-off rate: $1.00/$6.00 per MTok
for `gemini-3.1-pro-preview`; cost = `input/1e6 * 1.00 + (output + thinking)/1e6 * 6.00`)

| run | scope | date | calls | input tokens | output tokens | thinking tokens | cost |
|---|---|---|---:|---:|---:|---:|---:|
| v1 | carleson + ergodic-theory + pfr | 2026-08-06 | 3,000 | 15,228,678 | 1,044,498 | 2,585,088 | $37.01 |
| v2 + v3 | carleson + ergodic-theory + pfr | 2026-08-08 | 5,998 (+2 sync retries) | 29,027,899 | 2,600,909 | 4,975,861 | $74.49 |
| v1 + v2 + v3 | sphere-eversion + flt + brownian-motion | 2026-08-10 | 8,388 | 26,788,074 | 3,229,825 | 7,051,732 | $88.48 |
| **total** | | | **17,386** | **71,044,651** | **6,875,232** | **14,612,681** | **$199.97** |

Restproj run's per-combination breakdown (from
`data/summaries/batch_ingest_summary_sphereeversion-flt-brownianmotion_20260810_gemini-3.1-pro-preview.json`):

| version | arm | input | output | thinking |
|---|---|---:|---:|---:|
| v1 | random | 3,066,546 | 297,889 | 801,750 |
| v1 | ranked | 3,133,650 | 308,511 | 751,773 |
| v1 | ranked_cosine | 3,258,538 | 301,509 | 730,739 |
| v2 | random | 2,977,074 | 297,981 | 955,210 |
| v2 | ranked | 3,036,722 | 311,327 | 749,615 |
| v2 | ranked_cosine | 3,141,106 | 308,230 | 801,807 |
| v3 | random | 2,655,534 | 473,564 | 765,301 |
| v3 | ranked | 2,709,590 | 466,184 | 818,412 |
| v3 | ranked_cosine | 2,809,314 | 464,630 | 677,125 |

Zero failures, zero structural violations across all 9 combinations x 932
rows (8,388/8,388 succeeded on the first attempt) - no retries needed,
unlike both prior runs (35/3,000 and 2/5,998 transient failures
respectively).

## Running time

| run | jobs | submitted | last job succeeded | wall time |
|---|---:|---|---|---|
| v1, 3proj | 3 batch jobs | 2026-08-06 | - | "within minutes" (not separately logged) |
| v2+v3, 3proj | 6 batch jobs | 2026-08-08 | - | ~3.5 minutes (all 6 created and finished) |
| v1+v2+v3, restproj | 9 batch jobs | 2026-08-10 21:30:50 UTC | 2026-08-10 21:41:31 UTC | **10m 41s** (submit-to-all-succeeded); individual jobs ranged 5m 51s-10m 38s |

All well under Google's quoted "up to ~24h" Batch API turnaround, consistent
with every prior run in this folder.

**Pipeline bug found and fixed during this run:** `submit_batch_jobs_restproj.py`
(and its `_v2v3` predecessor, left untouched as historical record) polled with
`state = str(job.state)`, comparing against a `TERMINAL_STATES` set of bare
strings (`"JOB_STATE_SUCCEEDED"`, etc.) - but the installed `google-genai`
version stringifies `job.state` as `"JobState.JOB_STATE_SUCCEEDED"` (the enum's
qualified name), so the membership check never matched and the poll loop spun
indefinitely even after all 9 jobs succeeded server-side. Fixed by stripping
the class-name prefix (`str(job.state).rsplit(".", 1)[-1]`) before comparing.
Caught because the jobs' own `create_time`/`end_time` (queried directly from
the Vertex API) showed they'd finished 15+ minutes before the local script
had downloaded anything. No cost impact - the bug was in polling/downloading
already-complete jobs, not in resubmission.

## Grand total across the whole prompt-comparison effort

**17,386 real API calls, 71.0M input / 6.9M output / 14.6M thinking tokens,
~$200.00** spent on `gemini-3.1-pro-preview` via Vertex AI Batch API across
both project scopes (6 of the 7 non-excluded all7proj projects - carleson,
ergodic-theory, pfr, sphere-eversion, flt, brownian-motion;
localic-caratheodory stays excluded per the 2026-08-06 all7proj-narrowing
decision) and all nine version x arm combinations.
