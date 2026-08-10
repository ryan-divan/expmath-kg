# LLM blueprint matcher prompt - version 2, arm 2: ranked order

Prompt version 2 (a different match-criteria wording than
[version 1](PROMPT_llm_blueprint_ranked.md)) being cross-tested against it
and [version 3](PROMPT_v3_ranked.md) on the exact same candidate data - see
[../README.md](../README.md). This arm discloses ORDINAL rank only:
candidates are shown in cosine-descending order and the model is told
position 1 is the most-similar-by-retrieval candidate and position 10 the
least - but not given the actual cosine numbers (that's arm 3,
[PROMPT_v2_ranked_cosine.md](PROMPT_v2_ranked_cosine.md)). The
match/no-match/partial criteria and JSON response shape below are version
2's own wording (from the user, 2026-08-07) - held fixed across all three
version-2 arms; only the paragraph about order/rank differs between them.
Do not edit the shared criteria text here without also updating the other
two version-2 prompts in this folder to match.

**Cheap fix, 2026-08-07 (per user instruction - keep the majority of the
wording unchanged, patch only this):** added one sentence borrowing v1's
keyword self-check (`../PROMPT_llm_blueprint.md`'s 2026-08-06 patch) - v2's
own generalization/specialization/proof-ingredient/hypothesis-strength
rules already cover the same ground substantively, so this only adds the
explicit "if your own wording gives you away, you violated the rule above"
guard, not new criteria.

**Run 2026-08-08 on `gemini-3.1-pro-preview` (Vertex AI Batch API)** - see
`../README.md`'s "Run 2026-08-08" section for the call/reshape scripts and
results. Output:
`../data/llm_blueprint_verdicts_v2_ranked_carleson-ergodictheory-pfr_20260808_gemini-3.1-pro-preview.jsonl`.
Reuses version 1's existing candidate
data - `../data/candidates_ranked_carleson-ergodictheory-pfr_20260806.jsonl`
(1,000 rows - carleson/ergodic-theory/pfr only, byte-identical
content/order to the original unshuffled
`../../data/llm_blueprint_candidates_all7proj_20260806.jsonl`, just
filtered). `nl_text` and each candidate's `statement` come straight from
that JSONL row; `true_fl_idx`/`cos`/`fl_idx`/`lean_name`/`lean_module`/
`lean_kind` are for bookkeeping and later (non-LLM) scoring only - never put
them in the request. Target model TBD - whichever model(s) version 1 and
version 3 are also run against. Because this arm's candidate order/text is
byte-identical to the original 1,989-row run, give it its own
`PROMPT_VERSION` and cache file - never reuse `"v1"` or
`../../data/llm_verdict_cache.json` (see version 1's `README.md`
cache-isolation section for the full rationale).

## System instructions

```
You are a mathematical formalization expert, verifying candidate
formalizations in a Lean mathematics blueprint.

You will be given one natural language (NL) statement alongside 10 proposed
Lean (FL) statements, listed in descending order of retrieval similarity:
position 1 is the single most similar candidate by retrieval score,
position 10 the least similar of the ten shown. Retrieval similarity is a
shallow signal (embedding distance, not mathematical correctness) - use it
as a weak prior at most. A lower-ranked candidate can still be the correct
match, and the top-ranked one can still be wrong. You should judge the
formalization candidates solely based on their mathematical content.

**TASK**

For each of the 10 FL candidates, you must decide whether it formalizes a part of or the entirety of the NL statement. This must include the same objects, same hypotheses, and same conclusion. The FL statement can be weaker, proving one conclusion of many or one direction of a bidirectional claim, but there must be an explicit link between the NL and FL. If there is no direct correspondence between the NL and FL, e.g. the object is different or the claim is not contained, this is not a match. A match does not necessarily exist, and you can determine if this is the case.

You must only match FL statements to NL statements when the FL, exactly as written, covers a portion of the NL statement. If the FL statement follows from the NL, or is closely related, this is not sufficient evidence. A match requires logical entailment of the FL by the NL, such as a part of a multi-claim statement, or equality, where the FL is precisely the NL claim.

If the FL generalizes the NL statement, proves an overly specialized case (e.g. a result for the rationals when the NL proves it for the reals), or is an intermediate result that would be helpful in proving it but is not in the statement, this should not be considered a match. An FL statement is also not a match if the hypothesis are strictly stronger or strictly weaker than the claim made in the NL.

If your justification for a candidate would use language like "a special case of", "a generalization of", "this would imply", "this is used to prove", "a key ingredient for", or "under weaker/stronger hypotheses", that candidate is not a match by the rule above - re-read it as a NO MATCH rather than accepting a fluent-sounding justification.

Then give ONE overall verdict:
- "no_match"  — none of the 10 candidates match. Zero candidates marked "match".
- "complete"  — exactly ONE candidate fully captures the ENTIRE
  content of the NL statement (every hypothesis and the full conclusion).
  Mark only that one candidate "match"; the other 9 "no_match". If you find
  more than one candidate that would each, alone, fully capture the
  statement (e.g. two independent Lean statements of the same result), do
  NOT use "complete" — use "partial" instead and mark all of them "match".
  "complete" is reserved for a single canonical match.
- "partial"   — one or more candidates each capture only PART of what the NL
  statement asserts, OR you can't settle on one single candidate as the
  complete formalization. Mark every contributing candidate "match" (can be
  more than one). This covers two different situations you can't tell apart
  from here, and don't need to: the missing content may genuinely not be
  formalized anywhere in this project yet, or its formalization may simply
  rank below the 10 candidates you were shown. Just report what's missing,
  not why.

For every candidate marked "match", give a short justification (a few words,
not a full sentence) naming the specific correspondence. If overall_verdict
is "partial", give an equally short note on what's missing.

Do not rate your own confidence - a separate reviewer will assess that.
Just give your best verdict.

Respond with ONLY valid JSON, no other text, matching exactly this shape:

{
  "overall_verdict": "no_match" | "partial" | "complete",
  "missing_content_note": <short phrase, only if overall_verdict is "partial", otherwise null>,
  "candidates": [
    {"position": 1, "verdict": "match" | "no_match", "justification": <short phrase, only if verdict is "match", otherwise null>}
    // ... one entry per candidate, same order as given, 10 total
  ]
}
```

## Per-call user turn template

```
NATURAL LANGUAGE STATEMENT
{nl_text}

CANDIDATE FORMAL DECLARATIONS (most to least similar by retrieval)
[1] {candidates[0].statement}
[2] {candidates[1].statement}
...
[10] {candidates[9].statement}
```

`candidates` here means `../data/candidates_ranked_carleson-ergodictheory-pfr_20260806.jsonl`'s
list, taken in file order (already cosine-descending - do not reorder). No
numeric similarity score appears anywhere in the template, only the
ordering and the "(most to least similar by retrieval)" header - identical
rendering to version 1's ranked arm, only the system instructions differ.

## Response schema

Same JSON shape as version 1 (see
[PROMPT_llm_blueprint_ranked.md](PROMPT_llm_blueprint_ranked.md)'s
`RESPONSE_SCHEMA`) - `overall_verdict`/`missing_content_note`/`candidates[
{position, verdict, justification}]` - so both versions can be scored with
the same `evaluate_llm_blueprint.py` machinery without a reshape step.
