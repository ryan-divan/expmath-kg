# -*- coding: utf-8 -*-
"""Calls claude-opus-5 (Vertex AI) with prompt version 3's persona/rules/schema
- imported directly from build_batch_requests_v2v3.py, so this is byte-identical
system/user-turn text to the already-scored gemini-3.1-pro-preview v3 run, making
the two directly comparable - at a configurable output_config.effort (default
"high", not "max": call_opus5_max.py's v1 rerun used "max"; this script exists to
see whether "high" gets comparable quality for less spend, per user request).

Supports --project to score a single project's rows only (e.g. carleson) as a
cheap pilot before committing to a full run across all rows in an arm's dataset.
Supports --scope to pick which candidates dataset to read (3proj = the original
carleson/ergodic-theory/pfr slice; all7proj = all 7 projects, built by
`build_ordering_datasets.py --scope all7proj`), matching that script's SCOPES.

    python call_v3_opus5.py --arm ranked_cosine --project carleson
    python call_v3_opus5.py --arm ranked_cosine --project carleson --pilot 10
    python call_v3_opus5.py --arm ranked_cosine --scope all7proj      # all 7 projects, one arm
    python call_v3_opus5.py                                    # full run, all arms, all rows in DATASET_FILES
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from anthropic import AnthropicVertex, APIStatusError

import build_batch_requests_v2v3 as bbr
from build_verdicts_from_v3 import reshape_verdict

PROJECT = "brcl-cstm-r-seas-cs-alpha"
REGION = "global"  # only region with quota for anthropic-claude-opus-5 on this project - see call_opus5_max.py
MODEL = "claude-opus-5"

DATA_DIR = Path(__file__).resolve().parent / "data"
CANDIDATES_DIR = DATA_DIR / "candidates"
OUT_DIR = DATA_DIR / "opus5_v3_output"
CACHE_DIR = DATA_DIR / "opus5_v3_cache"

ARMS = ["random", "ranked", "ranked_cosine"]

# Mirrors build_ordering_datasets.py's SCOPES - keep in sync with that script.
SCOPES = {
    "3proj": {"projects_label": "carleson-ergodictheory-pfr", "run_date": "20260806"},
    "all7proj": {"projects_label": "all7proj", "run_date": "20260809"},
}


def dataset_files(scope: str) -> dict:
    s = SCOPES[scope]
    label, run_date = s["projects_label"], s["run_date"]
    return {arm: f"candidates_{arm}_{label}_{run_date}.jsonl" for arm in ARMS}

MAX_WORKERS = 12
MAX_RETRIES = 5

# Same content translated from Vertex's Gemini-style schema (OBJECT/STRING) to
# standard JSON Schema (lowercase types) for output_config.format - mirrors how
# call_opus5_max.py translated v1's RESPONSE_SCHEMA. Source: bbr.V3_RESPONSE_SCHEMA.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "verdict": {"type": "string", "enum": ["formalizes", "not"]},
                    "reason": {"type": "string"},
                },
                "required": ["id", "verdict", "reason"],
                "additionalProperties": False,
            },
        },
        "formalizes": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["verdicts", "formalizes"],
    "additionalProperties": False,
}

_print_lock = threading.Lock()


def prompt_version(arm: str, effort: str) -> str:
    # Distinct from every other call script's PROMPT_VERSION (v1's "ordering-{arm}-opus5-max-v1",
    # v1's Gemini "v1", v2/v3's Gemini "{version}-{arm}-gemini-3.1-pro-preview-v1") - see
    # README.md's cache-isolation section. Never reuse another script's version string.
    return f"v3-{arm}-opus5-{effort}-v1"


def cache_path(arm: str, effort: str) -> Path:
    return CACHE_DIR / f"cache_v3_{arm}_{effort}.json"


def load_cache(arm: str, effort: str) -> dict:
    path = cache_path(arm, effort)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(arm: str, effort: str, cache: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path(arm, effort), "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)


def call_one(client: AnthropicVertex, arm: str, effort: str, row: dict) -> dict:
    key = f"v3|{arm}|{prompt_version(arm, effort)}|{row['project']}|{row['nl_id']}"
    system = bbr.V3_PERSONA + bbr.V3_TASK_INTROS[arm] + bbr.V3_RULES
    user = bbr.v3_user_turn(arm, row)

    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=16000,
                output_config={"effort": effort, "format": {"type": "json_schema", "schema": RESPONSE_SCHEMA}},
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            text = next(b.text for b in resp.content if b.type == "text")
            raw_verdict = json.loads(text)
            verdict = reshape_verdict(raw_verdict, len(row["candidates"]))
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
                "nl_text": row["nl_text"],
                "true_fl_idx": row["true_fl_idx"],
                "candidates": row["candidates"],
                "raw_verdict": raw_verdict,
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
        "nl_text": row.get("nl_text"), "true_fl_idx": row.get("true_fl_idx"),
        "candidates": row.get("candidates"),
        "raw_verdict": None, "verdict": None, "usage": None,
        "stop_reason": None, "error": last_err,
    }


def run_arm(client: AnthropicVertex, arm: str, effort: str, rows: list, out_path: Path) -> None:
    cache = load_cache(arm, effort)
    results = [None] * len(rows)
    to_call = []
    for i, row in enumerate(rows):
        key = f"v3|{arm}|{prompt_version(arm, effort)}|{row['project']}|{row['nl_id']}"
        if key in cache:
            results[i] = cache[key]
        else:
            to_call.append((i, row))

    with _print_lock:
        print(f"[{arm}/{effort}] {len(rows)} rows, {len(rows) - len(to_call)} cached, {len(to_call)} to call")

    done = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(call_one, client, arm, effort, row): i for i, row in to_call}
        for fut in as_completed(futures):
            i = futures[fut]
            result = fut.result()
            results[i] = result
            key = result["id"]
            cache[key] = result
            done += 1
            if done % 5 == 0 or done == len(to_call):
                save_cache(arm, effort, cache)
                with _print_lock:
                    print(f"[{arm}/{effort}] {done}/{len(to_call)} done", flush=True)

    save_cache(arm, effort, cache)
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
        print(f"[{arm}/{effort}] wrote {out_path} - {n_err} errors, "
              f"{total_in} input / {total_out} output ({total_think} thinking) tokens, "
              f"~${cost:.2f} at $5/$25 per MTok (first-party rate; Vertex may add a regional premium)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=int, default=None,
                         help="only call the first N rows (after --project filtering, if any)")
    parser.add_argument("--arm", choices=ARMS, default=None, help="restrict to one arm")
    parser.add_argument("--project", default=None,
                         help="restrict to one project's rows, e.g. carleson")
    parser.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--scope", choices=list(SCOPES), default="3proj",
                         help="which candidates dataset to read - see build_ordering_datasets.py's SCOPES")
    args = parser.parse_args()

    client = AnthropicVertex(project_id=PROJECT, region=REGION)
    arms = [args.arm] if args.arm else ARMS
    files = dataset_files(args.scope)

    for arm in arms:
        with open(CANDIDATES_DIR / files[arm], "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        if args.project:
            rows = [r for r in rows if r["project"] == args.project]
        if args.pilot:
            rows = rows[: args.pilot]

        suffix = "" if args.scope == "3proj" else f"_{args.scope}"
        if args.project:
            suffix += f"_{args.project}"
        if args.pilot:
            suffix += f"_pilot{args.pilot}"
        out_path = OUT_DIR / f"predictions_v3_{arm}_{args.effort}{suffix}.jsonl"
        run_arm(client, arm, args.effort, rows, out_path)


if __name__ == "__main__":
    main()
