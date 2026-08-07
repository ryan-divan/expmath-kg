"""Builds the Vertex AI Batch API input JSONL files for the candidate-ordering
ablation's three arms - the actual request bodies Gemini will see, ready to
upload to GCS and submit via client.batches.create() (see
submit_batch_jobs.py for that half). Purely local - does NOT touch GCS or
submit anything, so it can be built and inspected before any cloud resource
exists or before gcloud auth is fixed.

System instructions below are copied verbatim from each arm's
PROMPT_llm_blueprint_{random,ranked,ranked_cosine}.md "System instructions"
fenced block, factored into one shared body (TASK through the JSON response
shape - byte-identical across all three arms by design, see README.md) plus
a per-arm intro paragraph (the only part that actually differs), rather
than tripled inline - if you edit the shared criteria in one .md, update
all three .md files AND SHARED_BODY below together, they must stay in sync.

Batch request format confirmed 2026-08-06 against Google's own sample file
(gs://cloud-samples-data/batch/prompt_for_batch_gemini_predict.jsonl):
`{"id": ..., "request": {...}}` where `request` is a normal generateContent
REST body in camelCase (`systemInstruction`, `generationConfig`,
`responseSchema`, `responseMimeType`) - NOT the Python SDK's snake_case
kwargs, which don't apply to batch input files.

    python build_batch_requests.py
"""
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = DATA_DIR / "batch_requests"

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

SHARED_BODY = """\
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

INTROS = {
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

DATASET_FILES = {
    "random": "candidates_random.jsonl",
    "ranked": "candidates_ranked.jsonl",
    "ranked_cosine": "candidates_ranked_cosine.jsonl",
}

MODEL = "gemini-3.1-pro-preview"

# Distinct per arm so nothing downstream (cache keys, output filenames) can ever
# confuse one arm's requests/results for another's - see README.md's
# "cache-isolation" section, which found a real bug this exact confusion would
# cause if these were left as one shared "v1".
PROMPT_VERSION = {
    "random": "ordering-random-v1",
    "ranked": "ordering-ranked-v1",
    "ranked_cosine": "ordering-ranked-cosine-v1",
}


def system_instruction(arm: str) -> dict:
    return {"parts": [{"text": INTROS[arm] + "\n\n" + SHARED_BODY}]}


def user_turn_text(arm: str, row: dict) -> str:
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


def build_request(arm: str, row: dict) -> dict:
    return {
        "contents": [{"role": "user", "parts": [{"text": user_turn_text(arm, row)}]}],
        "systemInstruction": system_instruction(arm),
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for arm, dataset_file in DATASET_FILES.items():
        rows = []
        with open(DATA_DIR / dataset_file, "r", encoding="utf-8") as f:
            for line in f:
                rows.append(json.loads(line))

        out_path = OUT_DIR / f"batch_requests_{arm}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for row in rows:
                # Traceable back to source row after the batch job completes -
                # Vertex batch output echoes each request's "id" alongside its response.
                key = f"{arm}|{PROMPT_VERSION[arm]}|{row['project']}|{row['nl_id']}"
                f.write(json.dumps({"id": key, "request": build_request(arm, row)}, ensure_ascii=False) + "\n")
        print(f"{arm}: wrote {len(rows)} requests to {out_path}")


if __name__ == "__main__":
    main()
