# -*- coding: utf-8 -*-
"""Builds Vertex AI Batch API input JSONL files for ALL NINE version×arm
combinations (v1/v2/v3 × random/ranked/ranked_cosine) on the "rest of the
projects" scope - sphere-eversion, flt, brownian-motion (932 rows: 78 + 255
+ 599) - per user instruction 2026-08-10, extending the
carleson/ergodic-theory/pfr run (`build_batch_requests_v2v3.py`,
`../old-judge-run/PROMPT_llm_blueprint.md`'s v1) to the 3 of the remaining 4
all7proj projects that aren't excluded (localic-caratheodory stays out, per
the 2026-08-06 all7proj-narrowing decision).

v2/v3's request builders are imported directly from
`build_batch_requests_v2v3.py` (unmodified, still the source of truth for
that wording) rather than copy-pasted. v1's system instructions/shared body/
response schema are copied verbatim from `prompts/PROMPT_llm_blueprint_*.md`
(byte-identical across all three arms as `call_opus5_max.py`'s
`SHARED_BODY`/`INTROS` already established for the same content).

Batch request format matches every prior run: `{"id": ..., "request": {...}}`,
camelCase `systemInstruction`/`generationConfig`/`responseSchema`. `id`
encodes `version|arm|project|nl_id`, same convention as v2v3's builder.

    python build_batch_requests_restproj.py
"""
import json
from pathlib import Path

from build_batch_requests_v2v3 import v2_request, v3_request

DATA_DIR = Path(__file__).resolve().parent / "data"
CANDIDATES_DIR = DATA_DIR / "candidates"
OUT_DIR = DATA_DIR / "batch_requests_restproj"

PROJECTS_LABEL = "sphereeversion-flt-brownianmotion"
CANDIDATES_RUN_DATE = "20260810"
ARMS = ["random", "ranked", "ranked_cosine"]
VERSIONS = ["v1", "v2", "v3"]
DATASET_FILES = {
    arm: f"candidates_{arm}_{PROJECTS_LABEL}_{CANDIDATES_RUN_DATE}.jsonl" for arm in ARMS
}

MODEL = "gemini-3.1-pro-preview"

# ---------------------------------------------------------------------------
# Version 1 - copied verbatim from prompts/PROMPT_llm_blueprint_{random,ranked,ranked_cosine}.md
# (same content as call_opus5_max.py's SHARED_BODY/INTROS, translated back to
# Vertex's camelCase/uppercase-type batch schema instead of that script's
# lowercase JSON-Schema-for-Anthropic translation).
# ---------------------------------------------------------------------------

V1_INTROS = {
    "random": """\
You are verifying candidate formalizations in a Lean mathematics blueprint.

You will see one natural-language (NL) mathematical statement and exactly 10
candidate Lean formal-language (FL) statements, in a random order that
carries no information about retrieval rank or similarity - do not infer
anything from their order or position number. Judge each candidate purely
on its mathematical content — nothing else is given to you on purpose.""",
    "ranked": """\
You are verifying candidate formalizations in a Lean mathematics blueprint.

You will see one natural-language (NL) mathematical statement and exactly 10
candidate Lean formal-language (FL) statements, listed in descending order
of retrieval similarity: [1] is the single most similar candidate by
retrieval score, [10] the least similar of the ten shown. Retrieval
similarity is a shallow signal (embedding distance, not mathematical
correctness) - use it as a weak prior at most. A lower-ranked candidate can
still be the correct match, and the top-ranked one can still be wrong.
Judge each candidate purely on its mathematical content — nothing else is
given to you on purpose beyond this ordering.""",
    "ranked_cosine": """\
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
you on purpose beyond this ordering and score.""",
}

V1_SHARED_BODY = """\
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
}\
"""

V1_RESPONSE_SCHEMA = {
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


def v1_user_turn(arm: str, row: dict) -> str:
    lines = [f"NATURAL LANGUAGE STATEMENT\n{row['nl_text']}\n"]
    if arm == "random":
        lines.append("CANDIDATE FORMAL DECLARATIONS")
        lines += [f"[{c['position']}] {c['statement']}" for c in row["candidates"]]
    elif arm == "ranked":
        lines.append("CANDIDATE FORMAL DECLARATIONS (most to least similar by retrieval)")
        lines += [f"[{c['position']}] {c['statement']}" for c in row["candidates"]]
    elif arm == "ranked_cosine":
        lines.append("CANDIDATE FORMAL DECLARATIONS (most to least similar by retrieval, cosine similarity shown)")
        lines += [f"[{c['position']}] (cos={c['cos']:.4f}) {c['statement']}" for c in row["candidates"]]
    else:
        raise ValueError(arm)
    return "\n".join(lines)


def v1_request(arm: str, row: dict) -> dict:
    system = V1_INTROS[arm] + "\n\n" + V1_SHARED_BODY
    return {
        "contents": [{"role": "user", "parts": [{"text": v1_user_turn(arm, row)}]}],
        "systemInstruction": {"parts": [{"text": system}]},
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseSchema": V1_RESPONSE_SCHEMA,
        },
    }


BUILDERS = {"v1": v1_request, "v2": v2_request, "v3": v3_request}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for version, build_request in BUILDERS.items():
        for arm in ARMS:
            rows = []
            with open(CANDIDATES_DIR / DATASET_FILES[arm], "r", encoding="utf-8") as f:
                for line in f:
                    rows.append(json.loads(line))

            out_path = OUT_DIR / f"batch_requests_{version}_{arm}.jsonl"
            with open(out_path, "w", encoding="utf-8") as f:
                for row in rows:
                    key = f"{version}|{arm}|{row['project']}|{row['nl_id']}"
                    f.write(json.dumps({"id": key, "request": build_request(arm, row)}, ensure_ascii=False) + "\n")
            print(f"{version} {arm}: wrote {len(rows)} requests to {out_path}")


if __name__ == "__main__":
    main()
