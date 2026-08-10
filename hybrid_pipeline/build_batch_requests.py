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

import config

SYSTEM_INSTRUCTIONS = """\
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
                    "justification": {"type": "STRING", "nullable": True},
                },
                "required": ["position", "verdict"],
            },
        },
        "final_coverage": {"type": "STRING", "enum": ["complete", "partial", "none"]},
        "missing_content_note": {"type": "STRING", "nullable": True},
    },
    "required": ["candidates", "final_coverage"],
}

MODEL = "gemini-3.1-pro-preview"
PROMPT_VERSION = "hybrid-pipeline-v1"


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
    parts = [f"NATURAL LANGUAGE STATEMENT\n{row['nl_text']}\n"]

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
