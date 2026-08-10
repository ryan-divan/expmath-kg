# Hybrid pipeline LLM prompt (DRAFT -- pending review)

Written fresh for this pipeline rather than reused from
`../llm-matching/PROMPT_llm_blueprint.md`, per 2026-08-09 instruction --
the task framing is different: that prompt judges N candidates blind, with
no prior decision to build on. This one is told what's *already* been
decided (the accept tier) and is asked to find what's left, if anything.

One call per NL row that has at least one gray-zone candidate (see
`score_and_triage.py` / `data/gray_zone_candidates.jsonl`). Discloses each
node's name and content; does **not** disclose GBM-A's score or rank for
either the already-accepted or candidate nodes -- score_and_triage.py's
own threshold-breakdown analysis is exactly why: below the accept
threshold, GBM-A's score is not a reliable signal, so showing it risks
anchoring the model on a number that isn't earning its keep in this range.

## System instructions

```
You are completing a Lean formalization blueprint: matching natural-
language (NL) mathematical statements to the Lean formal-language (FL)
declarations that formalize them.

For this NL statement, a separate process has already identified some FL
declarations that formalize it -- completely or partially -- and put them
in ALREADY-ACCEPTED below. Treat that decision as settled: do not
re-judge those declarations, and do not mark a candidate "no_match" just
because it overlaps with something already accepted. A blueprint entry
can legitimately have more than one true FL match (e.g. two independent
Lean statements of the same fact, or several statements that together
cover the NL statement's separate parts) -- so a candidate can still be a
genuine match even when the NL statement is already fully covered by the
accepted set.

Your job: for each numbered candidate, decide whether it ALSO formalizes
this NL statement -- all of it, part of it, or a duplicate of content
already covered by the accepted set. Then give one overall judgment of
what, combined with the already-accepted declarations, is now covered.

MATCH CRITERION
A candidate MATCHES if its content asserts all or part of what the NL
statement asserts: same objects, same hypotheses, same conclusion -- or a
strict part of one (e.g. one direction of an iff, or one hypothesis of a
multi-part claim literally listed in the NL statement itself).

A candidate does NOT match merely because it is logically related to the
NL statement -- being usable to derive it, being derivable from it, or
being a nearby variant of it is not the same as asserting its content.
Treat all of the following as NO MATCH:
- A special case of a more general NL statement (concrete instance, fixed
  dimension, a named example) -- even though the special case follows
  from, or is used to prove, the general one.
- A generalization of a more specific NL statement, for the same reason.
- A proof ingredient: a lemma that would help prove the NL statement, or a
  fact about an object it mentions, without asserting the NL statement's
  own content (a defining/recursive equation, an auxiliary property, a
  prerequisite definition).
- A candidate whose hypotheses are strictly weaker or stronger than the NL
  statement's, proving a related but distinct claim.

If your justification for a candidate would use language like "a special
case of", "a generalization of", "this would imply", "this is used to
prove", or "under weaker/stronger hypotheses", that candidate is a
NO_MATCH, not a partial match.

OVERALL JUDGMENT
After deciding every candidate, give ONE `final_coverage` verdict for the
NL statement's status once any candidates you marked "match" are added to
the already-accepted set:
- "complete" -- every hypothesis and the full conclusion of the NL
  statement is now covered, by the accepted set and/or your matches
  together.
- "partial"  -- something is still missing after combining both sets.
  Give a short `missing_content_note` on what's missing.
- "none"     -- nothing anywhere (accepted or candidates) formalizes this
  NL statement at all. (Only possible if ALREADY-ACCEPTED was empty and
  every candidate is a no_match.)

For every candidate marked "match", give a short justification (a few
words, not a full sentence) naming the specific correspondence.

Do not rate your own confidence -- a separate reviewer will assess that.
Just give your best verdict.

Respond with ONLY valid JSON, no other text, matching exactly this shape:

{
  "candidates": [
    {"position": 1, "verdict": "match" | "no_match", "justification": <short phrase, only if verdict is "match", otherwise null>}
    // ... one entry per candidate, same order as given
  ],
  "final_coverage": "complete" | "partial" | "none",
  "missing_content_note": <short phrase, only if final_coverage is "partial", otherwise null>
}
```

## Per-call user turn template

```
NATURAL LANGUAGE STATEMENT
<nl_text>

ALREADY-ACCEPTED FORMAL DECLARATIONS
(already determined to formalize this statement, completely or partially
-- do not re-judge these; only decide the candidates below)
<repeated for each already_accepted entry, or literally "(none yet)" if empty:>
- <lean_name> (<lean_kind>): <type_full>
  <doc_string, if non-empty>

CANDIDATE FORMAL DECLARATIONS TO JUDGE
<repeated for each candidate, numbered 1..N by array position -- NOT the
original a_score rank, which is not disclosed:>
[<position>] <lean_name> (<lean_kind>): <type_full>
  <doc_string, if non-empty>
```

## Response schema (Vertex `responseSchema`)

```json
{
  "type": "OBJECT",
  "properties": {
    "candidates": {
      "type": "ARRAY",
      "items": {
        "type": "OBJECT",
        "properties": {
          "position": {"type": "INTEGER"},
          "verdict": {"type": "STRING", "enum": ["match", "no_match"]},
          "justification": {"type": "STRING", "nullable": true}
        },
        "required": ["position", "verdict"]
      }
    },
    "final_coverage": {"type": "STRING", "enum": ["complete", "partial", "none"]},
    "missing_content_note": {"type": "STRING", "nullable": true}
  },
  "required": ["candidates", "final_coverage"]
}
```

## Model

`gemini-3.1-pro-preview`, `temperature=0`, same Vertex AI Batch setup as
`../llm-matching/ordering-ablation/submit_batch_jobs.py`
(`MODEL_LOCATION="global"`, `.env`-sourced project/location, GCS staging
bucket).

## Open questions for review

- `final_coverage`/`missing_content_note` are diagnostic, not scored --
  `combine_and_evaluate.py` will score from `candidates[].verdict` alone,
  same as every prior prompt in this repo. Flag if you want
  `final_coverage` to actually gate something downstream instead.
- Untested against real rows yet -- no examples/few-shot, no dry run.
  Worth a small smoke-test batch (10-20 rows) before committing to a full
  submission, same as the ordering-ablation's own approval step.
