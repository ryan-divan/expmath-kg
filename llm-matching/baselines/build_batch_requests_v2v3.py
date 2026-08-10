# -*- coding: utf-8 -*-
"""Builds Vertex AI Batch API input JSONL files for prompt versions 2 and 3
(prompts/PROMPT_v2_*.md, prompts/PROMPT_v3_*.md), each split into the same
three ordering arms as version 1 - random/ranked/ranked_cosine - reusing
version 1's exact candidate data (`data/candidates/candidates_{arm}_carleson-ergodictheory-pfr_20260806.jsonl`,
1,000 rows: carleson 180 + ergodic-theory 602 + pfr 218).

System instructions below are copied verbatim from prompts/PROMPT_v2_*.md
and prompts/PROMPT_v3_*.md (including each version's 2026-08-07 cheap-fix
patch) - if either .md file changes, update the matching constant here too.

Version 2 shares version 1's response shape
(`overall_verdict`/`missing_content_note`/`candidates`), so its
RESPONSE_SCHEMA is identical to version 1's. Version 3 has its own shape
(`verdicts`/`formalizes`) with no overall_verdict concept - see
`build_verdicts_from_v3.py` for how that gets reshaped into the standard
form after scoring.

Batch request format matches the original v1 run (confirmed against
Google's sample file): `{"id": ..., "request": {...}}`, camelCase
`systemInstruction`/`generationConfig`/`responseSchema`. `id` encodes
`version|arm|project|nl_id` so results join back to the source row without
relying on batch output order (not guaranteed to match input order).

    python build_batch_requests_v2v3.py
"""
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
CANDIDATES_DIR = DATA_DIR / "candidates"
OUT_DIR = DATA_DIR / "batch_requests_v2v3"

PROJECTS_LABEL = "carleson-ergodictheory-pfr"
ARMS = ["random", "ranked", "ranked_cosine"]
DATASET_FILES = {
    "random": f"candidates_random_{PROJECTS_LABEL}_20260806.jsonl",
    "ranked": f"candidates_ranked_{PROJECTS_LABEL}_20260806.jsonl",
    "ranked_cosine": f"candidates_ranked_cosine_{PROJECTS_LABEL}_20260806.jsonl",
}

MODEL = "gemini-3.1-pro-preview"

# Distinct per version+arm, matching v1's cache-isolation convention (README.md)
# - never reuse another version/arm/model's PROMPT_VERSION.
PROMPT_VERSION = {
    ("v2", arm): f"v2-{arm}-gemini-3.1-pro-preview-v1" for arm in ARMS
} | {
    ("v3", arm): f"v3-{arm}-gemini-3.1-pro-preview-v1" for arm in ARMS
}

# ---------------------------------------------------------------------------
# Version 2 - copied verbatim from prompts/PROMPT_v2_*.md
# ---------------------------------------------------------------------------

V2_INTROS = {
    "random": """\
You are a mathematical formalization expert, verifying candidate
formalizations in a Lean mathematics blueprint.

You will be given one natural language (NL) statement alongside 10 proposed
Lean (FL) statements, in a random order that carries no information about
retrieval rank or similarity - do not infer anything from their order or
position number. You should judge the formalization candidates solely based
on their mathematical content.""",
    "ranked": """\
You are a mathematical formalization expert, verifying candidate
formalizations in a Lean mathematics blueprint.

You will be given one natural language (NL) statement alongside 10 proposed
Lean (FL) statements, listed in descending order of retrieval similarity:
position 1 is the single most similar candidate by retrieval score,
position 10 the least similar of the ten shown. Retrieval similarity is a
shallow signal (embedding distance, not mathematical correctness) - use it
as a weak prior at most. A lower-ranked candidate can still be the correct
match, and the top-ranked one can still be wrong. You should judge the
formalization candidates solely based on their mathematical content.""",
    "ranked_cosine": """\
You are a mathematical formalization expert, verifying candidate
formalizations in a Lean mathematics blueprint.

You will be given one natural language (NL) statement alongside 10 proposed
Lean (FL) statements, listed in descending order of retrieval similarity
with each one's cosine similarity score shown: position 1 is the single
most similar candidate by retrieval score, position 10 the least similar
of the ten shown. This score measures embedding distance, not mathematical
correctness - a high score does not mean the content actually matches, and
a candidate scored well below 1 can still be exactly right. Use it as a
weak prior at most. You should judge the formalization candidates solely
based on their mathematical content.""",
}

V2_SHARED_BODY = """\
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
}\
"""

V2_RESPONSE_SCHEMA = {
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


def v2_user_turn(arm: str, row: dict) -> str:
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


def v2_request(arm: str, row: dict) -> dict:
    system = V2_INTROS[arm] + "\n\n" + V2_SHARED_BODY
    return {
        "contents": [{"role": "user", "parts": [{"text": v2_user_turn(arm, row)}]}],
        "systemInstruction": {"parts": [{"text": system}]},
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseSchema": V2_RESPONSE_SCHEMA,
        },
    }


# ---------------------------------------------------------------------------
# Version 3 - copied verbatim from prompts/PROMPT_v3_*.md
# ---------------------------------------------------------------------------

V3_PERSONA = """\
You are a world-class expert in formal mathematics and Lean 4
formalization, with deep experience reading Mathlib-style declarations and
mapping them to natural-language statements. Make no mistakes: every
verdict you give will be checked against ground truth, and your accuracy
on this task should exceed that of a human expert annotator. Verify each
verdict against the statement text before committing to it.

"""

V3_TASK_INTROS = {
    "random": """\
You are given a natural-language mathematical statement from a proof
blueprint, and a numbered list of 10 candidate Lean 4 declaration
statements, presented in a random order that carries no information about
retrieval rank or similarity - do not infer anything from the order or id
number. Decide which candidates (zero, one, or more) formalize the NL
statement -- i.e., the Lean declaration's type expresses the same
mathematical claim as the NL statement (matching hypotheses, conclusion,
and level of generality), not merely a related or supporting lemma.""",
    "ranked": """\
You are given a natural-language mathematical statement from a proof
blueprint, and a numbered list of 10 candidate Lean 4 declaration
statements retrieved by embedding similarity, listed in descending order
of similarity: id 1 is the most similar candidate by retrieval score, id 10
the least similar of the ten shown. Retrieval similarity is a shallow
signal (embedding distance, not mathematical correctness) - treat it as a
weak prior at most; a lower-ranked candidate can still be the correct
match, and the top-ranked one can still be wrong. Decide which candidates
(zero, one, or more) formalize the NL statement -- i.e., the Lean
declaration's type expresses the same mathematical claim as the NL
statement (matching hypotheses, conclusion, and level of generality), not
merely a related or supporting lemma.""",
    "ranked_cosine": """\
You are given a natural-language mathematical statement from a proof
blueprint, and a numbered list of 10 candidate Lean 4 declaration
statements retrieved by embedding similarity, listed in descending order
of similarity with each one's cosine similarity score shown: id 1 is the
most similar candidate by retrieval score, id 10 the least similar of the
ten shown. This score measures embedding distance, not mathematical
correctness - a high score does not mean the content actually matches, and
a candidate scored well below 1 can still be exactly right. Treat it as a
weak prior at most. Decide which candidates (zero, one, or more) formalize
the NL statement -- i.e., the Lean declaration's type expresses the same
mathematical claim as the NL statement (matching hypotheses, conclusion,
and level of generality), not merely a related or supporting lemma.""",
}

V3_RULES = """\


Rules:
- Multiple candidates can correctly formalize the same statement (e.g. it
  was split into cases, or a definition plus the theorem using it). Do not
  force a single pick.
- The NL statement may itself bundle multiple independent claims (e.g. "A
  holds, and separately B holds", or a list of related facts stated
  together). In that case, a candidate that faithfully formalizes just ONE
  of those independent claims still counts as formalizing the statement --
  do not reject it for failing to cover the parts it wasn't meant to
  address, and do not require a single candidate to cover everything.
- It is also valid for NONE of the candidates to formalize it -- do not
  force a match if none genuinely captures the claim.
- Judge only from the statement text given; no proof body is provided.
  Compare quantifiers, hypotheses, and conclusion directly.
- Be strict: a Lean statement that is more general, more specific, or
  proves a related-but-different fact does not count, even if topically
  close.
- A candidate that would help prove the NL statement (a proof ingredient,
  an auxiliary lemma, a prerequisite definition) but does not itself
  assert the NL statement's content does not count, even if closely
  related. If your reason for a candidate would use language like "a
  special case of", "a generalization of", "this would imply", "used to
  prove", or "a key ingredient for", treat that candidate as not
  formalizing the statement.\
"""

V3_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "verdicts": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "INTEGER"},
                    "verdict": {"type": "STRING", "enum": ["formalizes", "not"]},
                    "reason": {"type": "STRING"},
                },
                "required": ["id", "verdict", "reason"],
            },
        },
        "formalizes": {
            "type": "ARRAY",
            "items": {"type": "INTEGER"},
        },
    },
    "required": ["verdicts", "formalizes"],
}


def v3_numbered_candidates(arm: str, row: dict) -> str:
    if arm == "ranked_cosine":
        return "\n".join(f"[{c['position']}] (cos={c['cos']:.4f}) {c['statement']}" for c in row["candidates"])
    return "\n".join(f"[{c['position']}] {c['statement']}" for c in row["candidates"])


def v3_user_turn(arm: str, row: dict) -> str:
    return (
        f'NL statement:\n"""\n{row["nl_text"]}\n"""\n\n'
        f"Candidates:\n{v3_numbered_candidates(arm, row)}\n\n"
        'For each candidate, give its id, a verdict ("formalizes" or "not"), and a\n'
        "one-line reason. Then list the ids that formalize the statement.\n\n"
        "Return JSON only:\n"
        '{"verdicts": [{"id": <int>, "verdict": "formalizes"|"not", "reason": "<one line>"}],\n'
        ' "formalizes": [<ids>]}'
    )


def v3_request(arm: str, row: dict) -> dict:
    system = V3_PERSONA + V3_TASK_INTROS[arm] + V3_RULES
    return {
        "contents": [{"role": "user", "parts": [{"text": v3_user_turn(arm, row)}]}],
        "systemInstruction": {"parts": [{"text": system}]},
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseSchema": V3_RESPONSE_SCHEMA,
        },
    }


BUILDERS = {"v2": v2_request, "v3": v3_request}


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
