"""The LLM call itself - the piece README.md marked "Not yet built". Reads
data/llm_blueprint_candidates.jsonl (one row per NL statement, 10 cosine
candidates each - see collect_llm_blueprint_candidates.py), sends each row
through the approved prompt in PROMPT_llm_blueprint.md to gemini-2.5-pro on
Vertex AI, and writes verdicts to data/llm_blueprint_verdicts.jsonl.

Does NOT ask for confidence (dropped 2026-08-06, see the PROMPT_VERSION comment below) - that's
now call_llm_judge_verify.py's job, a second independent-judge call over PROMPT_llm_judge_verify.md
that reviews this stage's verdicts rather than trusting this model's self-reported confidence.

`true_fl_idx`/`cos`/`fl_idx`/`lean_name`/`lean_module`/`lean_kind` are read
from the input file for bookkeeping only and are NEVER placed in the request
sent to the model - only `nl_text` and each candidate's `statement` are.

Disk-cached by sha256(PROMPT_VERSION, model, nl_text, candidate statements)
so a crash/retry never re-bills an already-judged row (mirrors
gda/analysis/nl_fl_alignment.py's cache pattern). Safe to re-run; only rows
whose cache key is missing get billed.

    python call_llm_blueprint_judge.py [--max-workers 8] [--limit N]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path

from google import genai
from google.genai import types
from google.genai.types import HttpOptions

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gda" / "analysis"))
import embedding_similarity  # noqa: E402  (GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION)

DATA_DIR = Path(__file__).resolve().parent / "data"
CANDIDATES_PATH = DATA_DIR / "llm_blueprint_candidates.jsonl"
VERDICTS_PATH = DATA_DIR / "llm_blueprint_verdicts.jsonl"
CACHE_PATH = DATA_DIR / "llm_verdict_cache.json"

MODEL = "gemini-2.5-pro"  # matches the repo's LLM-judge convention (nl_fl_alignment.py, bipartite.py)
                          # overridable via --model (see main()) - added 2026-08-06 when pro's
                          # quota ran out mid-run; MODEL is folded into the cache key already, so
                          # switching model for the remaining rows cannot collide with or corrupt
                          # rows already judged under the other model. _judge_row stamps each
                          # cached verdict with "_model" so a mixed-model dataset stays auditable.

# Bump whenever SYSTEM_PROMPT or the response schema changes - folded into the cache key so a
# prompt edit re-judges every row instead of serving stale verdicts against the old rubric.
#
# EXCEPTION (2026-08-06): confidence was dropped from this stage's prompt/schema partway through
# the 1,989-row run (1,185 rows already billed under this version, with confidence fields) because
# a separate stage-2 judge (call_llm_judge_verify.py, from PROMPT_llm_judge_verify.md) now owns
# confidence entirely and never reads stage-1's confidence anyway - so the two schema variants
# below are harmless to mix under one version tag; bumping this would just re-bill the 1,185
# already-judged rows for no benefit. Rows judged before this change have "verdict_confidence" /
# "confidence" keys; rows judged after do not - callers must treat both as absent-or-present, not
# assume either way.
PROMPT_VERSION = "v1"  # PROMPT_llm_blueprint.md, approved 2026-08-05

# Copied verbatim from PROMPT_llm_blueprint.md's "System instructions" block, MINUS the confidence
# paragraph/fields (see PROMPT_VERSION comment above) - keep in sync if that file changes.
SYSTEM_PROMPT = """\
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

Respond with ONLY valid JSON, no other text, matching exactly this shape:

{
  "overall_verdict": "no_match" | "partial" | "complete",
  "missing_content_note": <short phrase, only if overall_verdict is "partial", otherwise null>,
  "candidates": [
    {"position": 1, "verdict": "match" | "no_match", "justification": <short phrase, only if verdict is "match", otherwise null>}
    // ... one entry per candidate, same order as given, 10 total
  ]
}
"""


def _response_schema() -> types.Schema:
    return types.Schema(
        type=types.Type.OBJECT,
        properties={
            "overall_verdict": types.Schema(type=types.Type.STRING, enum=["no_match", "partial", "complete"]),
            "missing_content_note": types.Schema(type=types.Type.STRING, nullable=True),
            "candidates": types.Schema(
                type=types.Type.ARRAY,
                items=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "position": types.Schema(type=types.Type.INTEGER),
                        "verdict": types.Schema(type=types.Type.STRING, enum=["match", "no_match"]),
                        "justification": types.Schema(type=types.Type.STRING, nullable=True),
                    },
                    required=["position", "verdict"],
                ),
            ),
        },
        required=["overall_verdict", "candidates"],
    )


def _user_turn(nl_text: str, candidates: list[dict]) -> str:
    lines = [f"NATURAL LANGUAGE STATEMENT\n{nl_text}\n", "CANDIDATE FORMAL DECLARATIONS"]
    for c in candidates:
        lines.append(f"[{c['position']}] {c['statement']}")
    return "\n".join(lines)


# Every model this row type has ever been judged under, across all runs so far - used ONLY to
# decide whether a row still needs judging (see _already_judged below), never to pick which model
# judges a NEW row (that's always the current --model). Add to this list if a future run
# introduces yet another model, so its rows are recognized as already-done too.
KNOWN_MODELS = ("gemini-2.5-pro", "gemini-2.5-flash", "claude-sonnet-5-manual")


def _cache_key(nl_text: str, candidates: list[dict], model: str | None = None) -> str:
    h = hashlib.sha256()
    h.update(PROMPT_VERSION.encode("utf-8"))
    h.update(b"\x00")
    h.update((model or MODEL).encode("utf-8"))
    h.update(b"\x00")
    h.update(nl_text.encode("utf-8"))
    for c in candidates:
        h.update(b"\x00")
        h.update((c["statement"] or "").encode("utf-8"))
    return h.hexdigest()


def _lookup_verdict(nl_text: str, candidates: list[dict], cache: dict) -> dict | None:
    """Find this row's cached verdict under WHATEVER model actually judged it (KNOWN_MODELS is
    checked in preference order - gemini-2.5-pro first - so if a row was accidentally double-judged
    under two models, as happened briefly on 2026-08-06, the earlier/preferred model's verdict wins
    rather than an arbitrary one). Returns None if no model has judged this row yet."""
    for m in KNOWN_MODELS:
        key = _cache_key(nl_text, candidates, model=m)
        if key in cache:
            return cache[key]
    return None


def _already_judged(nl_text: str, candidates: list[dict], cache: dict) -> bool:
    """A row counts as done once ANY model has judged it - switching --model (e.g. when one
    model's quota runs out) must fill the gap left by the previous model, not re-judge everything
    that model already covered. This is why the 2026-08-06 gemini-2.5-flash switch briefly started
    re-billing all 1,989 rows instead of just the ~144 pro left unjudged - caught and fixed before
    it ran past ~120 rows (see project memory)."""
    return _lookup_verdict(nl_text, candidates, cache) is not None


def _structurally_valid(verdict: dict) -> bool:
    """Free sanity check from the README/prompt: complete -> exactly one "match";
    no_match -> zero; partial -> one or more. A violation means the model didn't follow
    instructions, not a genuine edge case - such rows get one retry."""
    n_match = sum(1 for c in verdict["candidates"] if c["verdict"] == "match")
    if len(verdict["candidates"]) != 10:
        return False
    overall = verdict["overall_verdict"]
    if overall == "complete":
        return n_match == 1
    if overall == "no_match":
        return n_match == 0
    if overall == "partial":
        return n_match >= 1
    return False


def _judge_row(client: genai.Client, nl_text: str, candidates: list[dict]) -> dict:
    contents = _user_turn(nl_text, candidates)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0,
        response_mime_type="application/json",
        response_schema=_response_schema(),
    )
    response = client.models.generate_content(model=MODEL, contents=contents, config=config)
    verdict = json.loads(response.text)
    if not _structurally_valid(verdict):
        # One retry - append an explicit correction nudge rather than silently accepting an
        # inconsistent verdict (see README: this is a hard constraint from the prompt).
        retry_contents = contents + (
            "\n\n(Your previous response violated the stated constraint linking overall_verdict "
            "to the number of \"match\" candidates. Re-answer, making sure: complete => exactly "
            "one match, no_match => zero matches, partial => one or more matches.)"
        )
        response = client.models.generate_content(model=MODEL, contents=retry_contents, config=config)
        verdict = json.loads(response.text)
        verdict["_retried"] = True
        verdict["_structurally_valid_after_retry"] = _structurally_valid(verdict)
    else:
        verdict["_retried"] = False
        verdict["_structurally_valid_after_retry"] = True
    verdict["_model"] = MODEL
    return verdict


def _load_cache() -> dict[str, dict]:
    if not CACHE_PATH.exists():
        return {}
    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        print(f"call_llm_blueprint_judge: cache at {CACHE_PATH} unreadable - treating as empty")
        return {}


def _save_cache(cache: dict[str, dict]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = CACHE_PATH.with_suffix(f"{CACHE_PATH.suffix}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    tmp_path.replace(CACHE_PATH)


def main():
    global MODEL
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="only judge the first N rows (smoke test)")
    parser.add_argument("--model", type=str, default=MODEL, help="override the model (e.g. gemini-2.5-flash)")
    args = parser.parse_args()

    MODEL = args.model

    rows = []
    with open(CANDIDATES_PATH, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    if args.limit:
        rows = rows[: args.limit]

    client = genai.Client(
        vertexai=True,
        project=embedding_similarity.GOOGLE_CLOUD_PROJECT,
        location=embedding_similarity.GOOGLE_CLOUD_LOCATION,
        # timeout in ms - without this, a request whose socket dies mid-flight (e.g. the host
        # sleeping) hangs its worker thread forever; ThreadPoolExecutor.as_completed then never
        # returns for that future and the whole run silently stalls.
        http_options=HttpOptions(api_version="v1", timeout=120_000),
    )

    cache = _load_cache()
    keys = [_cache_key(row["nl_text"], row["candidates"]) for row in rows]  # this run's write-key
    todo = [(row, key) for row, key in zip(rows, keys) if not _already_judged(row["nl_text"], row["candidates"], cache)]
    print(f"call_llm_blueprint_judge: {len(todo)}/{len(rows)} rows not yet judged by ANY model "
          f"(new rows will use model={MODEL}, prompt={PROMPT_VERSION})")

    n_retried = 0
    n_still_invalid = 0
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futures = {
                pool.submit(_judge_row, client, row["nl_text"], row["candidates"]): key
                for row, key in todo
            }
            done = 0
            for future in concurrent.futures.as_completed(futures):
                key = futures[future]
                try:
                    verdict = future.result()
                except Exception as e:
                    print(f"call_llm_blueprint_judge: FAILED for a row (key={key[:12]}...): {e}")
                    continue
                if verdict.get("_retried"):
                    n_retried += 1
                    if not verdict.get("_structurally_valid_after_retry"):
                        n_still_invalid += 1
                cache[key] = verdict
                done += 1
                if done % 20 == 0:
                    _save_cache(cache)
                    print(f"call_llm_blueprint_judge: judged {done}/{len(todo)} "
                          f"({n_retried} retried, {n_still_invalid} still invalid after retry)")
        # Unconditional final flush - `done == len(todo)` above is not a reliable end-of-run
        # signal whenever ANY row in the batch failed (done then never reaches len(todo)), which
        # silently dropped successfully-judged, already-billed rows from the on-disk cache on
        # 2026-08-06 (they still made it into VERDICTS_PATH below since that reads the in-memory
        # cache, masking the loss until the next resume re-billed them). Always save what's in
        # memory before moving on, whether or not every row in this batch succeeded.
        _save_cache(cache)
        print(f"call_llm_blueprint_judge: judged {done}/{len(todo)} "
              f"({n_retried} retried, {n_still_invalid} still invalid after retry)")

    n_exported = 0
    with open(VERDICTS_PATH, "w", encoding="utf-8") as f:
        for row in rows:
            verdict = _lookup_verdict(row["nl_text"], row["candidates"], cache)
            if verdict is None:
                continue
            n_exported += 1
            f.write(json.dumps({
                "project": row["project"],
                "nl_id": row["nl_id"],
                "nl_text": row["nl_text"],
                "true_fl_idx": row["true_fl_idx"],
                "candidates": row["candidates"],
                "verdict": verdict,
            }, ensure_ascii=False) + "\n")

    print(f"\nwrote verdicts for {n_exported}/{len(rows)} rows to {VERDICTS_PATH}")


if __name__ == "__main__":
    main()
