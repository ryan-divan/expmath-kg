"""Stage 2 of the blueprint matcher: an independent skeptical judge that reviews stage 1's
verdicts (call_llm_blueprint_judge.py) rather than trusting its self-reported confidence. Prompt
approved in PROMPT_llm_judge_verify.md (2026-08-06 draft) - this is the "different call, no memory
of proposing the matches" reviewer described there.

Reads stage 1's own cache (data/llm_verdict_cache.json) directly, joined against
data/llm_blueprint_candidates.jsonl for nl_text/candidates - NOT data/llm_blueprint_verdicts.jsonl,
which stage 1 only (re)writes once its whole run finishes. Reading the cache instead means this
script can run CONCURRENTLY with an in-progress stage 1 run: stage 1 flushes its cache every 20
rows, so this picks up newly-judged rows as they land and simply has less to do on a later rerun,
same idempotent-cache pattern as stage 1 itself. For every candidate the matcher marked "match",
this judge independently re-checks the correspondence and scores soundness_confidence; it also
scores overall_verdict_confidence for the matcher's classification as a whole. It never proposes
matches of its own - matcher output is fixed input here.

Disk-cached by sha256(PROMPT_VERSION, model, nl_text, candidate statements, matcher's verdict) -
the matcher's own verdict is folded into the key (unlike stage 1's key) because this judge's output
depends on what it's reviewing: if stage 1 is ever re-judged and its verdicts change, this cache
correctly treats those rows as unseen rather than serving a stale review of the old verdict.

    python call_llm_judge_verify.py [--max-workers 8] [--limit N]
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
import call_llm_blueprint_judge as stage1  # noqa: E402  (stage 1's cache + cache-key function; same dir, already on sys.path[0])

DATA_DIR = Path(__file__).resolve().parent / "data"
CANDIDATES_PATH = DATA_DIR / "llm_blueprint_candidates.jsonl"
OUT_PATH = DATA_DIR / "llm_blueprint_verified.jsonl"
CACHE_PATH = DATA_DIR / "llm_verify_cache.json"

MODEL = "gemini-2.5-pro"  # same model as stage 1 for now - see PROMPT_llm_judge_verify.md's
                          # "Open questions" note on cross-model judging as a future option

PROMPT_VERSION = "v1"  # PROMPT_llm_judge_verify.md, draft 2026-08-06

# Copied verbatim from PROMPT_llm_judge_verify.md's "System instructions" block - keep in sync if
# that file changes (and bump PROMPT_VERSION).
SYSTEM_PROMPT = """\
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
"""


def _response_schema() -> types.Schema:
    return types.Schema(
        type=types.Type.OBJECT,
        properties={
            "overall_verdict_confidence": types.Schema(type=types.Type.NUMBER),
            "overall_verdict_note": types.Schema(type=types.Type.STRING, nullable=True),
            "candidates": types.Schema(
                type=types.Type.ARRAY,
                items=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "position": types.Schema(type=types.Type.INTEGER),
                        "soundness_confidence": types.Schema(type=types.Type.NUMBER, nullable=True),
                        "note": types.Schema(type=types.Type.STRING, nullable=True),
                    },
                    required=["position"],
                ),
            ),
        },
        required=["overall_verdict_confidence", "candidates"],
    )


def _user_turn(nl_text: str, candidates: list[dict], matcher_verdict: dict) -> str:
    lines = [f"NATURAL LANGUAGE STATEMENT\n{nl_text}\n", "CANDIDATE FORMAL DECLARATIONS"]
    for c in candidates:
        lines.append(f"[{c['position']}] {c['statement']}")
    lines.append("")
    lines.append("MATCHER'S VERDICTS")
    lines.append(f"overall_verdict: {matcher_verdict['overall_verdict']}")
    lines.append(f"missing_content_note: {matcher_verdict.get('missing_content_note')}")
    mv_by_pos = {c["position"]: c for c in matcher_verdict["candidates"]}
    for c in candidates:
        mv = mv_by_pos[c["position"]]
        lines.append(f"[{c['position']}] verdict: {mv['verdict']}, justification: {mv.get('justification')}")
    return "\n".join(lines)


# Same rationale as stage 1's KNOWN_MODELS: lets a --model switch (e.g. quota exhaustion)
# fill the gap left by a previous model instead of re-verifying everything from scratch.
KNOWN_MODELS = ("gemini-2.5-pro", "gemini-2.5-flash", "claude-sonnet-5-manual")


def _cache_key(nl_text: str, candidates: list[dict], matcher_verdict: dict, model: str | None = None) -> str:
    h = hashlib.sha256()
    for part in (PROMPT_VERSION, model or MODEL, nl_text):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    for c in candidates:
        h.update((c["statement"] or "").encode("utf-8"))
        h.update(b"\x00")
    # Fold in exactly the fields stage 2 is shown from stage 1 (not stage 1's confidence, which
    # this judge never sees - see module docstring).
    h.update(matcher_verdict["overall_verdict"].encode("utf-8"))
    h.update(str(matcher_verdict.get("missing_content_note")).encode("utf-8"))
    for c in matcher_verdict["candidates"]:
        h.update(b"\x00")
        h.update(c["verdict"].encode("utf-8"))
        h.update(str(c.get("justification")).encode("utf-8"))
    return h.hexdigest()


def _structurally_valid(matcher_verdict: dict, verify: dict) -> bool:
    """soundness_confidence must be non-null exactly for the positions the matcher marked
    "match", and null everywhere else - the free sanity check from PROMPT_llm_judge_verify.md."""
    mv_by_pos = {c["position"]: c["verdict"] for c in matcher_verdict["candidates"]}
    vf_by_pos = {c["position"]: c.get("soundness_confidence") for c in verify["candidates"]}
    if set(mv_by_pos) != set(vf_by_pos):
        return False
    for pos, mv in mv_by_pos.items():
        has_score = vf_by_pos[pos] is not None
        if (mv == "match") != has_score:
            return False
    return True


def _judge_row(client: genai.Client, nl_text: str, candidates: list[dict], matcher_verdict: dict) -> dict:
    contents = _user_turn(nl_text, candidates, matcher_verdict)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0,
        response_mime_type="application/json",
        response_schema=_response_schema(),
    )
    response = client.models.generate_content(model=MODEL, contents=contents, config=config)
    verify = json.loads(response.text)
    if not _structurally_valid(matcher_verdict, verify):
        retry_contents = contents + (
            "\n\n(Your previous response violated the stated constraint: soundness_confidence "
            "must be non-null exactly for the positions the matcher marked \"match\", and null "
            "for every other position. Re-answer respecting that constraint.)"
        )
        response = client.models.generate_content(model=MODEL, contents=retry_contents, config=config)
        verify = json.loads(response.text)
        verify["_retried"] = True
        verify["_structurally_valid_after_retry"] = _structurally_valid(matcher_verdict, verify)
    else:
        verify["_retried"] = False
        verify["_structurally_valid_after_retry"] = True
    verify["_model"] = MODEL
    return verify


def _lookup_verify(nl_text: str, candidates: list[dict], matcher_verdict: dict, cache: dict) -> dict | None:
    """Find this row's cached verification under WHATEVER model actually produced it (checked in
    KNOWN_MODELS preference order). Returns None if no model has verified this row yet."""
    for m in KNOWN_MODELS:
        key = _cache_key(nl_text, candidates, matcher_verdict, model=m)
        if key in cache:
            return cache[key]
    return None


def _already_verified(nl_text: str, candidates: list[dict], matcher_verdict: dict, cache: dict) -> bool:
    return _lookup_verify(nl_text, candidates, matcher_verdict, cache) is not None


def _load_cache() -> dict[str, dict]:
    if not CACHE_PATH.exists():
        return {}
    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        print(f"call_llm_judge_verify: cache at {CACHE_PATH} unreadable - treating as empty")
        return {}


def _save_cache(cache: dict[str, dict]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = CACHE_PATH.with_suffix(f"{CACHE_PATH.suffix}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    tmp_path.replace(CACHE_PATH)


def _load_stage1_rows() -> list[dict]:
    """Join llm_blueprint_candidates.jsonl against stage 1's OWN cache (not its export file, which
    only exists once a full stage-1 run finishes) - lets this script run concurrently with an
    in-progress stage 1 run and pick up whatever's been judged so far. Uses stage1._lookup_verdict
    (checks every model in stage1.KNOWN_MODELS, not just stage1's current MODEL setting) since
    stage 1 rows may have been judged by more than one model (see stage 1's 2026-08-06
    gemini-2.5-flash fallback when gemini-2.5-pro's quota ran out mid-run)."""
    stage1_cache = stage1._load_cache()
    rows = []
    with open(CANDIDATES_PATH, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            verdict = stage1._lookup_verdict(row["nl_text"], row["candidates"], stage1_cache)
            if verdict is not None:
                rows.append({**row, "verdict": verdict})
    return rows


def main():
    global MODEL
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="only verify the first N rows (smoke test)")
    parser.add_argument("--model", type=str, default=MODEL, help="override the model (e.g. gemini-2.5-flash)")
    args = parser.parse_args()

    MODEL = args.model

    rows = _load_stage1_rows()
    print(f"call_llm_judge_verify: {len(rows)}/1989 stage-1 rows available to verify "
          f"(stage 1 may still be running)")
    if args.limit:
        rows = rows[: args.limit]

    client = genai.Client(
        vertexai=True,
        project=embedding_similarity.GOOGLE_CLOUD_PROJECT,
        location=embedding_similarity.GOOGLE_CLOUD_LOCATION,
        http_options=HttpOptions(api_version="v1", timeout=120_000),
    )

    cache = _load_cache()
    keys = [_cache_key(row["nl_text"], row["candidates"], row["verdict"]) for row in rows]  # write-keys
    todo = [
        (row, key) for row, key in zip(rows, keys)
        if not _already_verified(row["nl_text"], row["candidates"], row["verdict"], cache)
    ]
    print(f"call_llm_judge_verify: {len(todo)}/{len(rows)} rows not yet verified by ANY model "
          f"(new rows will use model={MODEL}, prompt={PROMPT_VERSION})")

    n_retried = 0
    n_still_invalid = 0
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futures = {
                pool.submit(_judge_row, client, row["nl_text"], row["candidates"], row["verdict"]): key
                for row, key in todo
            }
            done = 0
            for future in concurrent.futures.as_completed(futures):
                key = futures[future]
                try:
                    verify = future.result()
                except Exception as e:
                    print(f"call_llm_judge_verify: FAILED for a row (key={key[:12]}...): {e}")
                    continue
                if verify.get("_retried"):
                    n_retried += 1
                    if not verify.get("_structurally_valid_after_retry"):
                        n_still_invalid += 1
                cache[key] = verify
                done += 1
                if done % 20 == 0:
                    _save_cache(cache)
                    print(f"call_llm_judge_verify: verified {done}/{len(todo)} "
                          f"({n_retried} retried, {n_still_invalid} still invalid after retry)")
        # Unconditional final flush - see call_llm_blueprint_judge.py's identical fix (2026-08-06)
        # for why `done == len(todo)` alone is not a reliable end-of-batch signal.
        _save_cache(cache)
        print(f"call_llm_judge_verify: verified {done}/{len(todo)} "
              f"({n_retried} retried, {n_still_invalid} still invalid after retry)")

    n_exported = 0
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for row in rows:
            verify = _lookup_verify(row["nl_text"], row["candidates"], row["verdict"], cache)
            if verify is None:
                continue
            n_exported += 1
            f.write(json.dumps({
                "project": row["project"],
                "nl_id": row["nl_id"],
                "true_fl_idx": row["true_fl_idx"],
                "candidates": row["candidates"],
                "matcher_verdict": row["verdict"],
                "verify": verify,
            }, ensure_ascii=False) + "\n")

    print(f"\nwrote verifications for {n_exported}/{len(rows)} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
