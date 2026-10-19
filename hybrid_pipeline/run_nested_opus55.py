"""
Fresh hybrid-pipeline LLM run under the leave-one-project-out triage bands,
on Claude Opus 5.5 via Vertex AI, and its score.

Input: data/nested_triage_gray_zone.jsonl and data/nested_accept_tier.csv,
both written by nested_triage.py (each project's gray zone and accept tier at
the band its own fold selected). Every gray row is judged from scratch -- no
earlier verdict file is read.

Prompt: build_batch_requests' SYSTEM_INSTRUCTIONS / user_turn_text (prompt
v2 with leanblueprint markup -- \\label, \\lean, \\uses, \\leanok -- stripped
from the NL statement). `is_true_local_match` stays in the row for scoring
only; user_turn_text never renders it.

Model: claude-opus-5-5, adaptive thinking (always on for this model),
effort "high" set explicitly (this model defaults to "medium"; the Opus 5 run
used "high"), structured output via output_config.format. No prompt caching:
on a Vertex smoke test every call wrote the system-prompt cache and none read
it, so the breakpoint only added the 25% write surcharge.

Verdicts are cached per (project, nl_row) in data/nested_opus55_cache.json as
they arrive, so an interrupted run resumes without re-paying.

    python run_nested_opus55.py --dry-run      # counts, one sample prompt, cost estimate
    python run_nested_opus55.py --limit 5      # smoke test
    python run_nested_opus55.py                # full run, then score
    python run_nested_opus55.py --score-only   # score what is cached
"""
from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent / "scripts" / "blueprint_generation"))
import _pathsetup  # noqa: F401

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

import config
from build_batch_requests import SYSTEM_INSTRUCTIONS, user_turn_text
from call_claude_models import CLAUDE_RESPONSE_SCHEMA
from npz_io import PROJECTS, REPO_ROOT, load_npz

MODEL = "claude-opus-5-5"
EFFORT = "high"
MAX_TOKENS = 16000
# First-party list price per MTok; Vertex bills at partner rates, so treat
# the estimate as an order of magnitude.
PRICE_IN, PRICE_OUT, PRICE_CACHE_WRITE, PRICE_CACHE_READ = 4.00, 20.00, 5.00, 0.20

ROWS_PATH = config.DATA_DIR / "nested_triage_gray_zone.jsonl"
ACCEPT_PATH = config.DATA_DIR / "nested_accept_tier.csv"
CACHE_PATH = config.DATA_DIR / "nested_opus55_cache.json"
VERDICTS_PATH = config.DATA_DIR / "nested_verdicts_claude_opus_5_5.jsonl"
RESULTS_PATH = config.DATA_DIR / "nested_hybrid_results.csv"

# model -> (short tag used in cache/result file names, first-party $/MTok:
# input, output, cache write, cache read)
MODELS = {
    "claude-opus-5-5": ("opus55", (4.00, 20.00, 5.00, 0.20)),
    "claude-opus-5": ("opus5", (5.00, 25.00, 6.25, 0.50)),
}


def configure(model="claude-opus-5-5", tag=""):
    """Point the runner at one model and one triage output (tag). The defaults
    reproduce the original Opus 5.5 file names; another model gets its own
    cache, verdict and result files so runs never mix."""
    global MODEL, PRICE_IN, PRICE_OUT, PRICE_CACHE_WRITE, PRICE_CACHE_READ
    global ROWS_PATH, ACCEPT_PATH, CACHE_PATH, VERDICTS_PATH, RESULTS_PATH
    short, (PRICE_IN, PRICE_OUT, PRICE_CACHE_WRITE, PRICE_CACHE_READ) = MODELS[model]
    MODEL = model
    ROWS_PATH = config.DATA_DIR / f"nested_triage_gray_zone{tag}.jsonl"
    ACCEPT_PATH = config.DATA_DIR / f"nested_accept_tier{tag}.csv"
    CACHE_PATH = config.DATA_DIR / f"nested_{short}_cache{tag}.json"
    VERDICTS_PATH = config.DATA_DIR / f"nested_verdicts_{model.replace('-', '_')}{tag}.jsonl"
    RESULTS_PATH = config.DATA_DIR / f"nested_hybrid_results{tag}{'' if short == 'opus55' else '_' + short}.csv"


def row_key(row):
    return f"{row['project']}|{row['nl_row']}"


def load_rows():
    with open(ROWS_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_cache():
    if CACHE_PATH.exists():
        with open(CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache):
    tmp = CACHE_PATH.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)
    tmp.replace(CACHE_PATH)


def make_client():
    import dotenv
    from anthropic import AnthropicVertex
    env = REPO_ROOT / ".env"
    project = dotenv.get_key(env, "GOOGLE_CLOUD_PROJECT")
    if not project:
        raise SystemExit("GOOGLE_CLOUD_PROJECT missing from .env")
    return AnthropicVertex(project_id=project, region="global"), project


def call_one(client, row):
    resp = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_INSTRUCTIONS,
        messages=[{"role": "user", "content": user_turn_text(row)}],
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": CLAUDE_RESPONSE_SCHEMA}},
    )
    u = resp.usage
    usage = {
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "cache_creation_input_tokens": u.cache_creation_input_tokens or 0,
        "cache_read_input_tokens": u.cache_read_input_tokens or 0,
        "stop_reason": resp.stop_reason,
    }
    if resp.stop_reason == "refusal":
        category = resp.stop_details.category if resp.stop_details else None
        return {"status": "refusal", "category": category, "usage": usage}
    if resp.stop_reason == "max_tokens":
        return {"status": "error", "message": "hit max_tokens", "usage": usage}
    text = next((b.text for b in resp.content if b.type == "text"), None)
    verdict = json.loads(text)
    if len(verdict["candidates"]) != len(row["candidates"]):
        return {"status": "error", "usage": usage,
                "message": f"{len(verdict['candidates'])} verdicts for {len(row['candidates'])} candidates"}
    return {"status": "ok", "verdict": verdict, "usage": usage}


def run(rows, cache, concurrency):
    from anthropic import APIStatusError
    client, project = make_client()
    todo = [r for r in rows if cache.get(row_key(r), {}).get("status") != "ok"]
    print(f"model {MODEL}  effort={EFFORT}  region=global  gcp_project={project}  cache={CACHE_PATH.name}")
    print(f"{len(todo)} call(s) to make ({len(rows) - len(todo)} already cached ok)")
    if not todo:
        return
    lock = threading.Lock()
    t0 = time.time()

    def record(row, fn):
        try:
            out = fn()
        except APIStatusError as e:
            out = {"status": "error", "message": f"HTTP {e.status_code}: {e.message}"}
        except Exception as e:  # noqa: BLE001 -- keep the run going, the row stays retryable
            out = {"status": "error", "message": f"{type(e).__name__}: {e}"}
        with lock:
            cache[row_key(row)] = out
        return out

    first = record(todo[0], lambda: call_one(client, todo[0]))
    print(f"  [1/{len(todo)}] {first['status']}  {first.get('message', '')}")
    save_cache(cache)
    done = 1
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(record, r, (lambda r=r: call_one(client, r))): r for r in todo[1:]}
        for fut in as_completed(futures):
            out = fut.result()
            done += 1
            if out["status"] != "ok":
                print(f"  [{done}/{len(todo)}] {row_key(futures[fut])}: {out['status']} {out.get('message', '')}")
            if done % 25 == 0 or done == len(todo):
                with lock:
                    save_cache(cache)
                print(f"  {done}/{len(todo)} done, {time.time() - t0:.0f}s")
    save_cache(cache)


def usage_report(cache):
    tot = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    for entry in cache.values():
        for k in tot:
            tot[k] += (entry.get("usage") or {}).get(k, 0)
    cost = (tot["input_tokens"] * PRICE_IN + tot["output_tokens"] * PRICE_OUT
            + tot["cache_creation_input_tokens"] * PRICE_CACHE_WRITE
            + tot["cache_read_input_tokens"] * PRICE_CACHE_READ) / 1e6
    print("token usage: " + "  ".join(f"{k}={v:,}" for k, v in tot.items()))
    print(f"~cost at first-party list price: ${cost:,.2f}")


def score(rows, cache):
    accept = pd.read_csv(ACCEPT_PATH)
    pred = {p: set() for p in PROJECTS}
    for r in accept.itertuples():
        pred[r.project].add((int(r.nl_row), int(r.lean_idx)))
    status = {"ok": 0, "refusal": 0, "error": 0, "missing": 0}
    with open(VERDICTS_PATH, "w", encoding="utf-8") as f:
        for row in rows:
            entry = cache.get(row_key(row))
            st = entry["status"] if entry else "missing"
            status[st] += 1
            if st != "ok":
                continue
            f.write(json.dumps({**row, "verdict": entry["verdict"]}, ensure_ascii=False) + "\n")
            for c, v in zip(row["candidates"], entry["verdict"]["candidates"]):
                if v["verdict"] == "match":
                    pred[row["project"]].add((int(row["nl_row"]), int(c["lean_idx"])))
    out = []
    for p in PROJECTS:
        true = {(i, int(j)) for i, m in enumerate(load_npz(p)["truth"]) for j in m}
        tp, fp, fn = len(pred[p] & true), len(pred[p] - true), len(true - pred[p])
        out.append(dict(database=p, tp=tp, fp=fp, fn=fn,
                        precision=tp / (tp + fp) if tp + fp else float("nan"), recall=tp / (tp + fn)))
    df = pd.DataFrame(out)
    tp, fp, fn = df.tp.sum(), df.fp.sum(), df.fn.sum()
    p, r = tp / (tp + fp), tp / (tp + fn)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"POOLED  P={p:.4f} R={r:.4f} F1={2 * p * r / (p + r):.4f} F2={5 * p * r / (4 * p + r):.4f}")
    print(f"rows: {status}  (non-ok rows contribute no gray-zone matches)")
    df.to_csv(RESULTS_PATH, index=False)


def dry_run(rows):
    n_cand = sum(len(r["candidates"]) for r in rows)
    chars = sum(len(user_turn_text(r)) for r in rows) + len(rows) * len(SYSTEM_INSTRUCTIONS)
    est_in = chars / 3.5
    # Opus 5 averaged ~600 output tokens (thinking included) per row at effort high.
    est_out = 600 * len(rows)
    print(f"{len(rows)} calls, {n_cand} gray candidates; by project: "
          + ", ".join(f"{p} {sum(r['project'] == p for r in rows)}" for p in PROJECTS))
    print(f"estimated ~{est_in / 1e6:.2f}M input / ~{est_out / 1e6:.2f}M output tokens "
          f"-> ~${(est_in * PRICE_IN + est_out * PRICE_OUT) / 1e6:,.0f} at first-party list price "
          f"(less with the system-prompt cache)")
    sample = config.DATA_DIR / "nested_opus55_sample_prompt.txt"
    sample.write_text("SYSTEM:\n" + SYSTEM_INSTRUCTIONS + "\n\nUSER:\n" + user_turn_text(rows[0]), encoding="utf-8")
    print(f"sample prompt -> {sample}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows (smoke test)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--tag", default="", help="suffix of a nested_triage.py --fixed-band output, e.g. _fixed_0.90_0.05; "
                                               "inputs, cache and outputs all use it")
    ap.add_argument("--model", default="claude-opus-5-5", choices=sorted(MODELS))
    args = ap.parse_args()
    configure(args.model, args.tag)

    rows = load_rows()
    if args.dry_run:
        dry_run(rows)
        return
    cache = load_cache()
    if not args.score_only:
        run(rows[:args.limit] if args.limit else rows, cache, args.concurrency)
    usage_report(cache)
    score(rows, cache)


if __name__ == "__main__":
    main()
