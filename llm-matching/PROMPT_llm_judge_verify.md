# LLM judge prompt (soundness + confidence verification)

Draft 2026-08-06. Second stage of the blueprint matcher, split out of
[PROMPT_llm_blueprint.md](PROMPT_llm_blueprint.md) so the model that proposed
each match is never the one grading how sure it should be. This judge is a
different call (ideally a different model, or at minimum a fresh context with
no memory of producing the matches) that only ever reviews someone else's
verdicts - it never proposes matches of its own.

Consumes one matcher output row: the same `nl_text` + 10 candidate
`statement`s from `llm_blueprint_candidates.jsonl`, plus the matcher's
`overall_verdict` / `missing_content_note` / per-candidate `verdict` +
`justification` from stage 1. Target: Gemini on Vertex AI, one call per
matcher output, `temperature=0`.

## System instructions

```
You are a skeptical reviewer checking another model's work in a Lean
mathematics blueprint pipeline. That model (the "matcher") was given one
natural-language (NL) mathematical statement and 10 candidate Lean
formal-language (FL) statements, and decided which candidates formalize the
NL statement.

You will see the NL statement, all 10 candidates, and the matcher's verdicts:
which candidates it marked "match" (with a short justification for each) or
"no_match", and its overall_verdict ("no_match" / "partial" / "complete").

Your job is NOT to re-derive the matches from scratch. It is to verify the
matcher's specific claims and rate how sound each one is. Be skeptical by
default: a justification that sounds plausible but glosses over a mismatched
hypothesis, quantifier, or conclusion should get a low score, not a high one
just because it reads fluently.

TASK
For each candidate the matcher marked "match", independently check whether
the correspondence actually holds by re-reading the NL statement and that
candidate's FL statement yourself. Give a soundness_confidence from 0.0 to
1.0:
- 1.0 = you independently confirm the correspondence is exact and unambiguous
- 0.5 = plausible, but you're genuinely unsure or the justification is too
  thin to confirm
- 0.0 = you believe the match is wrong - the candidate does not actually
  correspond to the NL statement the way the justification claims
If your score is below 1.0, give a short note (a few words) on what's
doubtful or wrong. Do not score candidates the matcher marked "no_match" -
leave those null.

Then rate overall_verdict_confidence from 0.0 to 1.0: given your per-candidate
soundness checks, how much do you trust the matcher's classification
("no_match" / "partial" / "complete") itself? A "complete" verdict resting on
a match you scored 0.3 should pull this confidence down, even if you aren't
proposing a different classification yourself. If you think the
classification is likely wrong given what you found, say so in
overall_verdict_note (short phrase); otherwise leave it null.

Respond with ONLY valid JSON, no other text, matching exactly this shape:

{
  "overall_verdict_confidence": <number, 0.0-1.0>,
  "overall_verdict_note": <short phrase if you doubt the classification, otherwise null>,
  "candidates": [
    {"position": 1, "soundness_confidence": <number 0.0-1.0, only if the matcher's verdict was "match", otherwise null>, "note": <short phrase, only if soundness_confidence < 1.0, otherwise null>}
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

MATCHER'S VERDICTS
overall_verdict: {matcher_output.overall_verdict}
missing_content_note: {matcher_output.missing_content_note}
[1] verdict: {matcher_output.candidates[0].verdict}, justification: {matcher_output.candidates[0].justification}
[2] verdict: {matcher_output.candidates[1].verdict}, justification: {matcher_output.candidates[1].justification}
...
[10] verdict: {matcher_output.candidates[9].verdict}, justification: {matcher_output.candidates[9].justification}
```

Same unshuffled cosine-descending order as stage 1, so candidate positions
line up 1:1 across both calls.

## Response schema (Vertex controlled generation)

```python
JUDGE_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "overall_verdict_confidence": {"type": "NUMBER"},
        "overall_verdict_note": {"type": "STRING", "nullable": True},
        "candidates": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "position": {"type": "INTEGER"},
                    "soundness_confidence": {"type": "NUMBER", "nullable": True},
                    "note": {"type": "STRING", "nullable": True},
                },
                "required": ["position"],
            },
        },
    },
    "required": ["overall_verdict_confidence", "candidates"],
}
```

Free structural sanity check to run on every response, no LLM needed:
`soundness_confidence` must be non-null exactly for the positions the matcher
marked "match", and null everywhere else. Re-query if violated.

## Open questions for the next iteration

- Whether to use a different model family for this call than the matcher
  (cross-model judging), not just a fresh context on the same model - fresh
  context alone still shares training-level biases with the matcher.
- Whether `soundness_confidence < 1.0` should trigger anything downstream
  (e.g. drop the candidate from "complete"/"partial" scoring, flag for human
  review) - not decided yet, this file only covers prompt shape.
