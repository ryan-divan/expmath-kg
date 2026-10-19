# -*- coding: utf-8 -*-
"""
Fresh LLM-judge baseline (Table I "LLM Judge") on Claude Opus 5.5 via Vertex
AI, scored on the same convention as the paper's other rows.

Input: the ranked_cosine candidates (top-10 Lean Finder cosine per NL
statement, each shown with its cosine score), restricted to the six projects.
Prompt: version 3 (Appendix C) -- persona/task/rules and user turn imported
from build_batch_requests_v2v3, with leanblueprint markup (\\label, \\lean,
\\uses, \\leanok) stripped from the NL statement first. `true_fl_idx` is never
rendered; it is not read at all -- scoring uses the npz truth.

Model: claude-opus-5-5, adaptive thinking (always on), effort "high" set
explicitly (this model defaults to "medium"; the Opus 5 run used "high"),
structured output. Verdicts cache per (project, nl_id) in
data/opus55_judge_cache.json, so an interrupted run resumes without re-paying.

Scoring: a predicted edge is every candidate judged "formalizes"; the reference
is all 1,680 npz truth edges of the six projects. Edges outside the top-10 count
as misses and predictions on statements with no recorded match count as false
positives; metrics are pooled TP/FP/FN.

    python run_judge_opus55.py --dry-run      # counts, sample prompt, cost estimate
    python run_judge_opus55.py --limit 5      # smoke test
    python run_judge_opus55.py                # full run, then score
    python run_judge_opus55.py --score-only
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts" / "blueprint_generation"))
sys.path.insert(0, str(REPO / "hybrid_pipeline"))
import _pathsetup  # noqa: E402,F401

import build_batch_requests_v2v3 as bbr  # noqa: E402
from build_batch_requests import strip_blueprint_markup  # noqa: E402  (hybrid_pipeline)
from build_verdicts_from_v3 import reshape_verdict  # noqa: E402
from call_v3_opus5 import RESPONSE_SCHEMA  # noqa: E402
from npz_io import PROJECTS, load_npz  # noqa: E402

MODEL = "claude-opus-5-5"
EFFORT = "high"
ARM = "ranked_cosine"
MAX_TOKENS = 16000
PRICE_IN, PRICE_OUT, PRICE_CACHE_WRITE, PRICE_CACHE_READ = 4.00, 20.00, 5.00, 0.20

DATA_DIR = HERE / "data"
CANDIDATES = DATA_DIR / "candidates" / "candidates_ranked_cosine_all7proj_20260809.jsonl"
CACHE_PATH = DATA_DIR / "opus55_judge_cache.json"
RESULTS_PATH = DATA_DIR / "opus55_judge_results.csv"
SYSTEM = bbr.V3_PERSONA + bbr.V3_TASK_INTROS[ARM] + bbr.V3_RULES

# model -> (short tag for file names, first-party $/MTok: input, output, cache write, cache read)
MODELS = {
    "claude-opus-5-5": ("opus55", (4.00, 20.00, 5.00, 0.20)),
    "claude-opus-5": ("opus5", (5.00, 25.00, 6.25, 0.50)),
}


def configure(model="claude-opus-5-5"):
    """Select the model; each model gets its own cache and results file."""
    global MODEL, PRICE_IN, PRICE_OUT, PRICE_CACHE_WRITE, PRICE_CACHE_READ, CACHE_PATH, RESULTS_PATH
    short, (PRICE_IN, PRICE_OUT, PRICE_CACHE_WRITE, PRICE_CACHE_READ) = MODELS[model]
    MODEL = model
    CACHE_PATH = DATA_DIR / f"{short}_judge_cache.json"
    RESULTS_PATH = DATA_DIR / f"{short}_judge_results.csv"


def row_key(row):
    return f"{row['project']}|{row['nl_id']}"


def user_turn(row):
    return bbr.v3_user_turn(ARM, {**row, "nl_text": strip_blueprint_markup(row["nl_text"])})


def load_rows():
    with open(CANDIDATES, encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if r["project"] in PROJECTS]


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
    project = dotenv.get_key(REPO / ".env", "GOOGLE_CLOUD_PROJECT")
    if not project:
        raise SystemExit("GOOGLE_CLOUD_PROJECT missing from .env")
    return AnthropicVertex(project_id=project, region="global"), project


def call_one(client, row):
    resp = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM,
        messages=[{"role": "user", "content": user_turn(row)}],
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": RESPONSE_SCHEMA}},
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
    raw = json.loads(next(b.text for b in resp.content if b.type == "text"))
    try:
        reshape_verdict(raw, len(row["candidates"]))  # structural check only
    except ValueError as e:
        return {"status": "error", "message": f"malformed verdict: {e}", "raw": raw, "usage": usage}
    return {"status": "ok", "formalizes": sorted(raw["formalizes"]), "raw": raw, "usage": usage}


def run(rows, cache, concurrency):
    from anthropic import APIStatusError
    client, project = make_client()
    todo = [r for r in rows if cache.get(row_key(r), {}).get("status") != "ok"]
    print(f"model {MODEL}  effort={EFFORT}  arm={ARM}  region=global  gcp_project={project}  cache={CACHE_PATH.name}")
    print(f"{len(todo)} call(s) to make ({len(rows) - len(todo)} already cached ok)")
    if not todo:
        return
    lock = threading.Lock()
    t0 = time.time()

    def record(row):
        try:
            out = call_one(client, row)
        except APIStatusError as e:
            out = {"status": "error", "message": f"HTTP {e.status_code}: {e.message}"}
        except Exception as e:  # noqa: BLE001 -- keep the run going, the row stays retryable
            out = {"status": "error", "message": f"{type(e).__name__}: {e}"}
        with lock:
            cache[row_key(row)] = out
        return out

    first = record(todo[0])
    print(f"  [1/{len(todo)}] {first['status']}  {first.get('message', '')}")
    save_cache(cache)
    done = 1
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(record, r): r for r in todo[1:]}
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
    status = {"ok": 0, "refusal": 0, "error": 0, "missing": 0}
    pred = {p: set() for p in PROJECTS}
    row_index = {}
    for p in PROJECTS:
        row_index.update({(p, str(nid)): i for i, nid in enumerate(load_npz(p)["nl_id"])})
    for row in rows:
        entry = cache.get(row_key(row))
        st = entry["status"] if entry else "missing"
        status[st] += 1
        if st != "ok":
            continue
        i = row_index[(row["project"], row["nl_id"])]
        by_pos = {c["position"]: c["fl_idx"] for c in row["candidates"]}
        pred[row["project"]] |= {(i, int(by_pos[k])) for k in entry["formalizes"]}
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
    print(f"POOLED  P={p:.4f} R={r:.4f} F1={2 * p * r / (p + r):.4f} F2={5 * p * r / (4 * p + r):.4f}  "
          f"(reference edges: {tp + fn})")
    print(f"rows: {status}  (non-ok rows contribute no predictions)")
    df.to_csv(RESULTS_PATH, index=False)


def check_alignment(rows):
    """The candidate file was built from matching/data/*.npz; confirm its rows
    and Lean indices line up with the npz the rest of the paper scores against."""
    bad = 0
    for p in PROJECTS:
        d = load_npz(p)
        idx = {str(nid): i for i, nid in enumerate(d["nl_id"])}
        names = d["lean_name"]
        for row in (r for r in rows if r["project"] == p):
            i = idx.get(row["nl_id"])
            if i is None or sorted(map(int, d["truth"][i])) != sorted(row["true_fl_idx"]) \
                    or any(str(names[c["fl_idx"]]) != c["lean_name"] for c in row["candidates"]):
                bad += 1
    return bad


def dry_run(rows):
    n_cand = sum(len(r["candidates"]) for r in rows)
    chars = sum(len(user_turn(r)) for r in rows) + len(rows) * len(SYSTEM)
    est_in, est_out = chars / 3.5, 700 * len(rows)
    print(f"{len(rows)} calls, {n_cand} candidates; by project: "
          + ", ".join(f"{p} {sum(r['project'] == p for r in rows)}" for p in PROJECTS))
    print(f"rows misaligned with the npz truth/lean names: {check_alignment(rows)}")
    print(f"estimated ~{est_in / 1e6:.2f}M input / ~{est_out / 1e6:.2f}M output tokens "
          f"-> ~${(est_in * PRICE_IN + est_out * PRICE_OUT) / 1e6:,.0f} at first-party list price "
          f"(less with the system-prompt cache)")
    sample = DATA_DIR / "opus55_judge_sample_prompt.txt"
    sample.write_text("SYSTEM:\n" + SYSTEM + "\n\nUSER:\n" + user_turn(rows[0]), encoding="utf-8")
    print(f"sample prompt -> {sample}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows (smoke test)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--model", default="claude-opus-5-5", choices=sorted(MODELS))
    args = ap.parse_args()
    configure(args.model)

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
