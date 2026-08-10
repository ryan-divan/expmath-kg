# -*- coding: utf-8 -*-
"""Reruns the three candidate-ordering-ablation arms on claude-opus-5 (Vertex AI,
output_config.effort="max") instead of gemini-3.1-pro-preview.

Vertex AI's Batch API does not support Anthropic models (Gemini only), so this
calls the synchronous Messages API directly via AnthropicVertex, with a thread
pool for concurrency. Only the "global" Vertex location has quota for
anthropic-claude-opus-5 on this project - us-central1/us-east5 returned
RESOURCE_EXHAUSTED (zero quota) even for a single call; confirmed via smoke
test before writing this script.

System instructions and user-turn template are copied verbatim from
build_batch_requests.py's SHARED_BODY/INTROS/user_turn_text - kept in sync by
construction (both should be edited together if the criteria text changes).
The response schema is the same content translated from Vertex's Gemini-style
schema (OBJECT/STRING, "nullable": true) to standard JSON Schema (lowercase
types, nullable via a ["string", "null"] union) for output_config.format.

Per README.md's "cache-isolation" section: this run gets its own
PROMPT_VERSION and its own cache file per arm, distinct from every other
call script's ("v1", "ordering-{arm}-v1") - reusing any of those would risk
silently returning a different run's cached verdict.

    python call_opus5_max.py --pilot 10          # 10 aligned rows x 3 arms = 30 calls
    python call_opus5_max.py                     # full run: 1000 rows x 3 arms = 3000 calls
    python call_opus5_max.py --arm random --pilot 10
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from anthropic import AnthropicVertex, APIStatusError

PROJECT = "brcl-cstm-r-seas-cs-alpha"
REGION = "global"  # only region with quota for anthropic-claude-opus-5 on this project - verified via smoke test
MODEL = "claude-opus-5"
EFFORT = "max"

DATA_DIR = Path(__file__).resolve().parent / "data"
CANDIDATES_DIR = DATA_DIR / "candidates"
OUT_DIR = DATA_DIR / "opus5_max_output"
CACHE_DIR = DATA_DIR / "opus5_max_cache"

ARMS = ["random", "ranked", "ranked_cosine"]
PROJECTS_LABEL = "carleson-ergodictheory-pfr"
DATASET_FILES = {
    "random": f"candidates_random_{PROJECTS_LABEL}_20260806.jsonl",
    "ranked": f"candidates_ranked_{PROJECTS_LABEL}_20260806.jsonl",
    "ranked_cosine": f"candidates_ranked_cosine_{PROJECTS_LABEL}_20260806.jsonl",
}

# Distinct from build_batch_requests.py's PROMPT_VERSION (ordering-{arm}-v1) and
# from ../call_llm_blueprint_judge.py's "v1" - see README.md cache-isolation section.
PROMPT_VERSION = {
    "random": "ordering-random-opus5-max-v1",
    "ranked": "ordering-ranked-opus5-max-v1",
    "ranked_cosine": "ordering-ranked-cosine-opus5-max-v1",
}

MAX_WORKERS = 6  # conservative given global endpoint is the only region with quota
MAX_RETRIES = 5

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

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "overall_verdict": {"type": "string", "enum": ["no_match", "partial", "complete"]},
        "missing_content_note": {"type": ["string", "null"]},
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "position": {"type": "integer"},
                    "verdict": {"type": "string", "enum": ["match", "no_match"]},
                    "justification": {"type": ["string", "null"]},
                },
                "required": ["position", "verdict", "justification"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["overall_verdict", "missing_content_note", "candidates"],
    "additionalProperties": False,
}

_print_lock = threading.Lock()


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


def load_cache(arm: str) -> dict:
    path = CACHE_DIR / f"cache_{arm}.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(arm: str, cache: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"cache_{arm}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)


def call_one(client: AnthropicVertex, arm: str, row: dict) -> dict:
    key = f"{arm}|{PROMPT_VERSION[arm]}|{row['project']}|{row['nl_id']}"
    system = INTROS[arm] + "\n\n" + SHARED_BODY
    user = user_turn_text(arm, row)

    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=16000,
                output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": RESPONSE_SCHEMA}},
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            text = next(b.text for b in resp.content if b.type == "text")
            verdict = json.loads(text)
            usage = {
                "input_tokens": resp.usage.input_tokens,
                "output_tokens": resp.usage.output_tokens,
                "thinking_tokens": (resp.usage.output_tokens_details.thinking_tokens
                                     if resp.usage.output_tokens_details else 0),
            }
            return {
                "id": key,
                "project": row["project"],
                "nl_id": row["nl_id"],
                "true_fl_idx": row["true_fl_idx"],
                "verdict": verdict,
                "usage": usage,
                "stop_reason": resp.stop_reason,
                "error": None,
            }
        except APIStatusError as e:
            last_err = f"{type(e).__name__}: {e}"
            if e.status_code == 429 or e.status_code >= 500:
                time.sleep(min(2 ** attempt, 30))
                continue
            break  # non-retryable 4xx
        except Exception as e:  # noqa: BLE001 - surfaced in output row, not swallowed
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(min(2 ** attempt, 30))

    return {
        "id": key, "project": row["project"], "nl_id": row["nl_id"],
        "true_fl_idx": row["true_fl_idx"], "verdict": None, "usage": None,
        "stop_reason": None, "error": last_err,
    }


def run_arm(client: AnthropicVertex, arm: str, rows: list, out_path: Path) -> None:
    cache = load_cache(arm)
    results = [None] * len(rows)
    to_call = []
    for i, row in enumerate(rows):
        key = f"{arm}|{PROMPT_VERSION[arm]}|{row['project']}|{row['nl_id']}"
        if key in cache:
            results[i] = cache[key]
        else:
            to_call.append((i, row))

    with _print_lock:
        print(f"[{arm}] {len(rows)} rows, {len(rows) - len(to_call)} cached, {len(to_call)} to call")

    done = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(call_one, client, arm, row): i for i, row in to_call}
        for fut in as_completed(futures):
            i = futures[fut]
            result = fut.result()
            results[i] = result
            key = result["id"]
            cache[key] = result
            done += 1
            if done % 5 == 0 or done == len(to_call):
                save_cache(arm, cache)
                with _print_lock:
                    print(f"[{arm}] {done}/{len(to_call)} done", flush=True)

    save_cache(arm, cache)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_err = sum(1 for r in results if r["error"])
    total_in = sum(r["usage"]["input_tokens"] for r in results if r["usage"])
    total_out = sum(r["usage"]["output_tokens"] for r in results if r["usage"])
    total_think = sum(r["usage"]["thinking_tokens"] for r in results if r["usage"])
    cost = total_in / 1e6 * 5 + total_out / 1e6 * 25
    with _print_lock:
        print(f"[{arm}] wrote {out_path} - {n_err} errors, "
              f"{total_in} input / {total_out} output ({total_think} thinking) tokens, "
              f"~${cost:.2f} at $5/$25 per MTok (first-party rate; Vertex may add a regional premium)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=int, default=None,
                         help="only call the first N rows (same N aligned rows across all arms)")
    parser.add_argument("--arm", choices=ARMS, default=None, help="restrict to one arm")
    args = parser.parse_args()

    client = AnthropicVertex(project_id=PROJECT, region=REGION)
    arms = [args.arm] if args.arm else ARMS

    for arm in arms:
        with open(CANDIDATES_DIR / DATASET_FILES[arm], "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        if args.pilot:
            rows = rows[: args.pilot]
        suffix = f"_pilot{args.pilot}" if args.pilot else ""
        out_path = OUT_DIR / f"predictions_{arm}{suffix}.jsonl"
        run_arm(client, arm, rows, out_path)


if __name__ == "__main__":
    main()
