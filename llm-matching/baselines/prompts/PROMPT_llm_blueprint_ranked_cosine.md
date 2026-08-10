# LLM blueprint matcher prompt - ordering ablation, arm 3: ranked + cosine

One of three arms testing whether disclosing retrieval order and/or cosine
similarity to the matcher changes its verdicts (see
[README.md](../README.md)). This arm discloses the full quantitative signal:
candidates are shown in cosine-descending order AND each is labeled with
its actual cosine similarity score
(`../data/candidates_ranked_cosine_carleson-ergodictheory-pfr_20260806.jsonl` - same content/order as arm 2's
`../data/candidates_ranked_carleson-ergodictheory-pfr_20260806.jsonl`; the only difference from that arm is that
this prompt's template renders the `cos` field into the text). Everything
else - the match/no-match/partial criteria, including the 2026-08-06
specialization/generalization/proof-ingredient exclusion paragraph - is
copied verbatim from `../../PROMPT_llm_blueprint.md` and held fixed across all
three arms; only the paragraph about order/rank/score differs. Do not edit
the shared criteria text here without also updating the other two prompts
in this folder to match. This is prompt version 1 - see [../prompts/](.)
for versions 2 and 3, different match-criteria wordings being cross-tested
against this one.

Consumes one row of `../data/candidates_ranked_cosine_carleson-ergodictheory-pfr_20260806.jsonl` per call (1,000
rows - carleson/ergodic-theory/pfr only, per 2026-08-06 instruction).
Target: `gemini-3.1-pro-preview` on Vertex AI, one call per NL statement,
`temperature=0`. **Before writing a call script for this arm, read README.md's "cache-isolation"
section** - this arm's candidate order/text is byte-identical to the
original 1,989-row run, so reusing `PROMPT_VERSION = "v1"` and/or
`../../data/llm_verdict_cache.json` will silently return that run's
verdicts instead of actually querying Gemini under this prompt.

`nl_text`, each candidate's `statement`, AND each candidate's `cos` are all
sent in this arm - `cos` is the one field the other two arms treat as
bookkeeping-only and withhold. `true_fl_idx`/`fl_idx`/`lean_name`/
`lean_module`/`lean_kind` remain bookkeeping-only here too - never put them
in the request.

## System instructions

```
You are verifying candidate formalizations in a Lean mathematics blueprint.

You will see one natural-language (NL) mathematical statement and exactly 10
candidate Lean formal-language (FL) statements, listed in descending order
of retrieval similarity with each one's cosine similarity score shown:
[1] is the single most similar candidate by retrieval score, [10] the
least similar of the ten shown. This score measures embedding distance,
not mathematical correctness - a high score does not mean the content
actually matches, and a candidate scored well below 1 can still be exactly
right. Use it as a weak prior at most; a lower-scored candidate can still
be the correct match, and the top-scored one can still be wrong. Judge each
candidate purely on its mathematical content — nothing else is given to
you on purpose beyond this ordering and score.

TASK
For each of the 10 candidates, decide whether it MATCHES the NL statement: it
does if its content formalizes all or part of what the NL statement asserts
(same objects, same hypotheses, same conclusion — or a strict part of one,
e.g. one direction of an iff, or one hypothesis of a multi-part claim). It
does NOT match if it concerns a different claim/object, or is unrelated
infrastructure with no direct correspondence to this statement's content.

A candidate does NOT match merely because it is logically related to the NL
statement - being usable to derive it, being derivable from it, or being a
nearby variant of it is not the same as asserting its content. Treat all of
the following as NO MATCH, not partial match, even though each is "related":
- A special case of a more general NL statement (e.g. the NL statement is
  about a general space/measure/exponent and the candidate assumes a
  concrete instance, a fixed dimension, ℝ specifically, or a named example)
  - even though the special case follows from, or is used to prove, the
  general one.
- A generalization of a more specific NL statement, for the same reason.
- A proof ingredient: a lemma that would help prove the NL statement, or a
  fact about an object the NL statement mentions, but that does not itself
  assert the NL statement's content (e.g. a defining/recursive equation of a
  function, an auxiliary property, a prerequisite definition).
- A candidate whose hypotheses are strictly weaker or stronger than the NL
  statement's, so it proves a related but distinct claim.

"One hypothesis of a multi-part claim" means a hypothesis or conjunct
literally listed in the NL statement itself - not a plausible-sounding
nearby condition. If your justification for a candidate would use language
like "a special case of", "a generalization of", "this would imply", "this
is used to prove", "a key ingredient for", or "under weaker/stronger
hypotheses", that candidate is a NO MATCH by the rule above, not a partial
match.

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

CANDIDATE FORMAL DECLARATIONS (most to least similar by retrieval, cosine similarity shown)
[1] (cos={candidates[0].cos:.4f}) {candidates[0].statement}
[2] (cos={candidates[1].cos:.4f}) {candidates[1].statement}
...
[10] (cos={candidates[9].cos:.4f}) {candidates[9].statement}
```

`candidates` here means `../data/candidates_ranked_cosine_carleson-ergodictheory-pfr_20260806.jsonl`'s list,
taken in file order (already cosine-descending - do not reorder). Round
`cos` to 4 decimal places when rendering, consistent with the value
already stored in the JSONL - don't add spurious precision.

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
