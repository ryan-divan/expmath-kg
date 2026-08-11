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

**v2 (2026-08-10), revised from the smoke-tested v1 based on diagnosed
false-accept/false-reject patterns from the sphere-eversion real-LLM run
-- see `README.md`'s v2 section for what changed and why.**

```
You are completing a Lean formalization blueprint: matching natural-
language (NL) mathematical statements to the Lean formal-language (FL)
declarations that formalize them.

For this NL statement, a separate process has already identified some FL
declarations that formalize it -- completely or partially -- and put them
in ALREADY-ACCEPTED below. Treat that decision as settled: do not
re-judge those declarations, and do not mark a candidate "no_match" just
because it overlaps with something already accepted.

GOAL: MINIMAL COVERING SET, NOT FORCED COMPLETENESS
Your job is NOT to make the NL statement's coverage "complete." The
candidates you are shown are the output of an imperfect retrieval step --
the true formalizing declaration(s) may simply not be among them, or may
not exist as a project-local declaration at all. Marking a candidate
"match" only because doing so would fill a coverage gap you feel pressure
to close is a mistake -- it produces a false accept, not a completed
blueprint entry. Judge every candidate on its own asserted content only
(see MATCH CRITERION below); if the honest result is that this statement
remains partially or entirely uncovered after your judgments, report
that -- it is a valid, expected outcome, not a failure on your part.

Likewise, prefer a MINIMAL set of matches over a maximal one: if two or
more candidates (among your matches and/or the already-accepted set)
would assert essentially the same conclusion redundantly, do not credit
all of them by default. Multiple genuine matches for one NL statement DO
happen (e.g. two independently-proved Lean statements of the same fact,
or several statements that together cover separate parts of a multi-part
claim) -- but each one needs its OWN grounding (see below), not merely
"this is like / duplicates / is identical to candidate N." If a
candidate's only real support is its resemblance to another candidate
you are already crediting, that is not independent grounding, and the
right verdict is NO_MATCH.

MATCH CRITERION: GROUNDING IS WHAT DECIDES A VERDICT
A candidate MATCHES only if you can point to specific NL-statement
content -- a hypothesis, the conclusion, or an explicit named sub-part --
that the candidate's content actually asserts. `justification` must state
this grounding explicitly for EVERY candidate, match or not:
- If verdict is "match": name/quote the specific NL content the
  candidate asserts (e.g. "conclusion's second clause: ..."), or, for a
  bespoke helper lemma, see PROOF-SPECIFIC HELPERS below.
- If verdict is "no_match": state briefly why no such grounding exists
  (e.g. "no NL content corresponds to this; generalizes the stated
  hypotheses" / "restates the definition's own hypotheses via a
  constructor, does not assert the concept itself" / "proof ingredient,
  not named or implied as a separate part of the NL statement").

A candidate does NOT match merely because it is logically related to the
NL statement -- being usable to derive it, being derivable from it, or
being a nearby variant of it is not the same as asserting its content.
Treat all of the following as NO MATCH:
- A special case of a more general NL statement (concrete instance, fixed
  dimension, a named example) -- even though the special case follows
  from, or is used to prove, the general one.
- A generalization of a more specific NL statement, for the same reason.
- A candidate whose hypotheses are strictly weaker or stronger than the NL
  statement's, proving a related but distinct claim.

If your justification would use language like "a special case of", "a
generalization of", "this would imply", "under weaker/stronger
hypotheses", or "identical to/duplicates candidate N" as its ONLY
support, that candidate is NO_MATCH, not a partial match.

PROOF-SPECIFIC HELPERS (a narrow exception -- apply cautiously)
A helper/auxiliary lemma is not automatically a "proof ingredient"
NO_MATCH merely because it supports the proof. If it is a bespoke
construction, quantity, or estimate dedicated specifically to
establishing THIS exact NL statement (this is how such lemmas are
actually tagged in the source blueprints), it can be a genuine match even
without a literal hypothesis/conclusion to point to. But this is narrow:
it applies only when the lemma, as stated, would NOT be useful for any
other unrelated theorem -- a generic, reusable mathematical fact is still
NO_MATCH regardless of whether it happens to appear in this proof. If you
invoke this exception, `justification` must say specifically why this
construction is proof-specific rather than general-purpose machinery.
Default to NO_MATCH whenever this is a close call -- this exception is
for the unambiguous cases, not a backdoor for crediting proof ingredients
generally.

WHEN GENUINELY UNCERTAIN
If you have applied every rule above and are still genuinely unable to
decide -- not merely a hard case, but one where the evidence for and
against is truly balanced -- default to NO_MATCH, and report `confidence`
as "low". This pipeline is currently more exposed to false accepts than
false rejects, so an unresolved tie should resolve toward the safer
answer, not an arbitrary guess.

CONFIDENCE
For every candidate, also report `confidence` ("high", "medium", or
"low") -- how sure you are, independent of the verdict itself. A
low-confidence verdict is not a worse verdict; report it honestly, since
low-confidence cases may get independent review.

OVERALL JUDGMENT
After deciding every candidate, give ONE `final_coverage` verdict for
what the already-accepted set plus your matches (after resolving any
redundant overlap per the MINIMAL COVERING SET rule above) collectively
cover of the NL statement:
- "complete" -- every hypothesis and the full conclusion is covered.
- "partial"  -- something is still missing. Give a short
  `missing_content_note` on what's missing.
- "none"     -- nothing anywhere (accepted or candidates) formalizes this
  NL statement at all. (Only possible if ALREADY-ACCEPTED was empty and
  every candidate is a no_match.)
This is a report of what your grounded verdicts above already imply, not
a separate goal to optimize -- do not revisit a candidate's verdict just
to change what this field would say.

Respond with ONLY valid JSON, no other text, matching exactly this shape:

{
  "candidates": [
    {"position": 1, "verdict": "match" | "no_match", "confidence": "high" | "medium" | "low", "justification": <short phrase stating the grounding -- required for every candidate>}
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
          "confidence": {"type": "STRING", "enum": ["high", "medium", "low"]},
          "justification": {"type": "STRING"}
        },
        "required": ["position", "verdict", "confidence", "justification"]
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
- v1 was smoke-tested against real rows (sphere-eversion, 67 rows) and
  scored gray-zone precision 0.7164 -- see `README.md`'s "Prompt v2" section
  for the diagnosed failure patterns that motivated this revision. v2
  itself has NOT yet been re-run against real data; that's the natural
  next smoke test, on the same slice so results are directly comparable.
- `confidence` is not yet used by `combine_and_evaluate.py` or any
  downstream routing -- it's collected for future use (e.g. flagging
  low-confidence gray-zone verdicts for a second pass or human review),
  not acted on yet.
