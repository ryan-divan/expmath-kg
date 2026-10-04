"""
Stage 2: builds the Vertex AI Batch API input JSONL from
data/gray_zone_candidates.jsonl -- one request per NL row that has at
least one gray-zone candidate, per PROMPT_hybrid_pipeline.md (system
instructions and response schema below are copied verbatim from that
file's fenced blocks; keep them in sync if the prompt changes).

Purely local -- does not touch GCS or submit anything, so it can be
inspected before any cloud resource exists (see submit_batch_jobs.py for
the actual paid step).

Batch request format: `{"id": ..., "request": {...}}` where `request` is
a normal generateContent REST body in camelCase (`systemInstruction`,
`generationConfig`, `responseSchema`), same as
../llm-matching/ordering-ablation/build_batch_requests.py.

    python build_batch_requests.py
"""
import json
import re

import config

SYSTEM_INSTRUCTIONS = """\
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
}\
"""

RESPONSE_SCHEMA = {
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
                    "justification": {"type": "STRING"},
                },
                "required": ["position", "verdict", "confidence", "justification"],
            },
        },
        "final_coverage": {"type": "STRING", "enum": ["complete", "partial", "none"]},
        "missing_content_note": {"type": "STRING", "nullable": True},
    },
    "required": ["candidates", "final_coverage"],
}

MODEL = "gemini-3.1-pro-preview"
PROMPT_VERSION = "hybrid-pipeline-v2-stripped"

# leanblueprint markup is removed from the NL statement before it reaches the
# model: \label{} slugs often name the true declaration outright (22% of v2
# gray-zone rows named a candidate), \lean{} IS the answer, \uses{} is the
# blueprint's dependency graph, and \leanok/\mathlibok/\notready record
# formalization status. v2 (unstripped) verdicts are not comparable.
_BLUEPRINT_MARKUP_RE = re.compile(r"\\(?:label|lean|uses)\{[^}]*\}|\\(?:leanok|mathlibok|notready)\b")


def strip_blueprint_markup(nl_text: str) -> str:
    return _BLUEPRINT_MARKUP_RE.sub("", nl_text)


def format_node(entry: dict) -> str:
    lines = [f"- {entry['lean_name']} ({entry['lean_kind']}): {entry['type_full']}"]
    if entry["doc_string"]:
        lines.append(f"  {entry['doc_string']}")
    return "\n".join(lines)


def format_candidate(position: int, entry: dict) -> str:
    lines = [f"[{position}] {entry['lean_name']} ({entry['lean_kind']}): {entry['type_full']}"]
    if entry["doc_string"]:
        lines.append(f"  {entry['doc_string']}")
    return "\n".join(lines)


def user_turn_text(row: dict) -> str:
    parts = [f"NATURAL LANGUAGE STATEMENT\n{strip_blueprint_markup(row['nl_text'])}\n"]

    parts.append(
        "ALREADY-ACCEPTED FORMAL DECLARATIONS\n"
        "(already determined to formalize this statement, completely or partially "
        "-- do not re-judge these; only decide the candidates below)"
    )
    if row["already_accepted"]:
        parts.append("\n".join(format_node(e) for e in row["already_accepted"]))
    else:
        parts.append("(none yet)")
    parts.append("")

    parts.append("CANDIDATE FORMAL DECLARATIONS TO JUDGE")
    parts.append("\n".join(format_candidate(i, c) for i, c in enumerate(row["candidates"], start=1)))

    return "\n".join(parts)


def build_request(row: dict) -> dict:
    return {
        "contents": [{"role": "user", "parts": [{"text": user_turn_text(row)}]}],
        "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTIONS}]},
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }


def main():
    rows = []
    with open(config.DATA_DIR / "gray_zone_candidates.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))

    out_path = config.DATA_DIR / "batch_requests.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            # Traceable back to source row after the batch job completes --
            # Vertex batch output echoes each request's "id" alongside its response.
            key = f"{PROMPT_VERSION}|{row['project']}|{row['nl_row']}"
            f.write(json.dumps({"id": key, "request": build_request(row)}, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} requests to {out_path}")


if __name__ == "__main__":
    main()
