# LLM blueprint matcher prompt

Approved 2026-08-05, split 2026-08-06: confidence rating moved out to a
second, independent judge (see [PROMPT_llm_judge_verify.md](PROMPT_llm_judge_verify.md))
so the model that proposes matches never also grades its own certainty.
This prompt now only decides verdicts + justifications, no confidence.

Consumes one row of
`matching-trials/llm/data/llm_blueprint_candidates.jsonl` per call (one NL
statement + its top-10 cosine candidates). Target: Gemini on Vertex AI, one
call per NL statement, `temperature=0`.

`nl_text` and each candidate's `statement` come straight from the JSONL row.
`true_fl_idx`/`cos`/`fl_idx`/`lean_name`/`lean_module`/`lean_kind` in that file
are for bookkeeping and later (non-LLM) scoring only - never put them in the
request.

## System instructions

```
You are verifying candidate formalizations in a Lean mathematics blueprint.

You will see one natural-language (NL) mathematical statement and exactly 10
candidate Lean formal-language (FL) statements. Judge each candidate purely
on its mathematical content — nothing else is given to you on purpose.

TASK
For each of the 10 candidates, decide whether it MATCHES the NL statement: it
does if its content formalizes all or part of what the NL statement asserts
(same objects, same hypotheses, same conclusion — or a strict part of one,
e.g. one direction of an iff, or one hypothesis of a multi-part claim). It
does NOT match if it concerns a different claim/object, or is unrelated
infrastructure with no direct correspondence to this statement's content.

Then give ONE overall verdict:
- "no_match"  — none of the 10 candidates match. Zero candidates marked "match".
- "complete"  — exactly ONE candidate, on its own, fully captures the ENTIRE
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

CANDIDATE FORMAL DECLARATIONS
[1] {candidates[0].statement}
[2] {candidates[1].statement}
...
[10] {candidates[9].statement}
```

Candidates go in unshuffled, in the same cosine-descending order the JSONL
already has them in - the prompt makes no claim about their order either way
(not "ranked", not "random"), so the model has nothing to anchor on.

## Response schema (Vertex controlled generation)

```python
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "overall_verdict": {"type": "STRING", "enum": ["no_match", "partial", "complete"]},
        "missing_content_note": {"type": "STRING", "nullable": True},
        "candidates": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "position": {"type": "INTEGER"},
                    "verdict": {"type": "STRING", "enum": ["match", "no_match"]},
                    "justification": {"type": "STRING", "nullable": True},
                },
                "required": ["position", "verdict"],
            },
        },
    },
    "required": ["overall_verdict", "candidates"],
}
```

Free structural sanity check to run on every response, no LLM needed:
`complete` ⟹ exactly one `"match"`; `no_match` ⟹ zero; `partial` ⟹ one or
more. Re-query if violated - it's a hard constraint from the prompt, not a
judgment call, so a violation means the model didn't follow instructions
rather than a genuine edge case.
