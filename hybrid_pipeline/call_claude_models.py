"""
Model-comparison test: runs the same v2 prompt (byte-identical to
build_batch_requests.py's SYSTEM_INSTRUCTIONS/RESPONSE_SCHEMA/
user_turn_text) against claude-opus-5 and claude-sonnet-5 via
AnthropicVertex, on the same sphere-eversion gray-zone slice already
scored with gemini-3.1-pro-preview -- so the three are directly
comparable on identical inputs.

Vertex's Claude models don't support the Batch API (see
../llm-matching/baselines/call_opus5_max.py, which this mirrors), so this
uses the synchronous Messages API with a thread pool instead. Caches
verdicts by (model, project, nl_row) to data/claude_cache.json so a
re-run doesn't re-pay for already-completed rows.

    python call_claude_models.py            # run + score
    python call_claude_models.py --dry-run  # print row/model counts only
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import dotenv
import numpy as np
import pandas as pd
from anthropic import AnthropicVertex, APIStatusError

import config
from build_batch_requests import PROMPT_VERSION, RESPONSE_SCHEMA, SYSTEM_INSTRUCTIONS, user_turn_text
from npz_io import REPO_ROOT, load_npz

MODELS = ["claude-opus-5"]
EFFORT = "high"
MAX_TOKENS = 8192
MAX_WORKERS = 10
PROJECT_FILTER = None  # None = all 6 projects

ENV_PATH = REPO_ROOT / ".env"
CACHE_PATH = config.DATA_DIR / "claude_cache.json"


def _to_claude_schema(node):
    """Converts a Gemini/Vertex-style responseSchema (uppercase type names,
    `nullable: True`) into standard JSON Schema as required by Claude's
    output_config.format.schema (lowercase types, no `nullable` keyword --
    use a type union with "null" instead; every "object" type must set
    `additionalProperties: false` explicitly)."""
    if isinstance(node, dict):
        out = {}
        nullable = node.get("nullable") is True
        for k, v in node.items():
            if k == "nullable":
                continue
            if k == "type" and isinstance(v, str):
                out[k] = v.lower()
            else:
                out[k] = _to_claude_schema(v)
        if nullable and "type" in out:
            out["type"] = [out["type"], "null"]
        if out.get("type") == "object":
            out.setdefault("additionalProperties", False)
        return out
    if isinstance(node, list):
        return [_to_claude_schema(v) for v in node]
    return node


CLAUDE_RESPONSE_SCHEMA = _to_claude_schema(RESPONSE_SCHEMA)


def load_rows():
    rows = []
    with open(config.DATA_DIR / "gray_zone_candidates.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if PROJECT_FILTER is None or row["project"] == PROJECT_FILTER:
                rows.append(row)
    return rows


def load_cache():
    if CACHE_PATH.exists():
        with open(CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache):
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)


def call_one(client, model, row):
    kwargs = dict(
        model=model,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_INSTRUCTIONS,
        messages=[{"role": "user", "content": user_turn_text(row)}],
        output_config={
            "effort": EFFORT,
            "format": {"type": "json_schema", "schema": CLAUDE_RESPONSE_SCHEMA},
        },
        thinking={"type": "adaptive"},
    )
    resp = client.messages.create(**kwargs)
    usage = {
        "input_tokens": resp.usage.input_tokens,
        "output_tokens": resp.usage.output_tokens,
        "thinking_tokens": (resp.usage.output_tokens_details.thinking_tokens
                             if resp.usage.output_tokens_details else 0),
    }
    if resp.stop_reason == "refusal":
        return {"status": "refusal", "usage": usage}
    text = next((b.text for b in resp.content if b.type == "text"), None)
    verdict = json.loads(text)
    if len(verdict["candidates"]) != len(row["candidates"]):
        raise ValueError(
            f"{model} row {row['project']}|{row['nl_row']}: "
            f"{len(verdict['candidates'])} verdicts, expected {len(row['candidates'])}"
        )
    return {"status": "ok", "verdict": verdict, "usage": usage}


def run(rows, project, dry_run):
    if dry_run:
        print(f"[dry-run] would call {len(MODELS)} models x {len(rows)} rows = {len(MODELS) * len(rows)} requests")
        return {}

    dotenv.load_dotenv(ENV_PATH)
    gcp_project = dotenv.get_key(ENV_PATH, "GOOGLE_CLOUD_PROJECT")
    client = AnthropicVertex(project_id=gcp_project, region="global")

    cache = load_cache()
    results = {m: [] for m in MODELS}
    n_failed = {m: 0 for m in MODELS}

    tasks = []
    for model in MODELS:
        for row in rows:
            key = f"{model}|{row['project']}|{row['nl_row']}"
            if cache.get(key, {}).get("status") == "ok":
                continue
            tasks.append((model, row, key))

    n_cached_ok = sum(1 for m in MODELS for r in rows if cache.get(f"{m}|{r['project']}|{r['nl_row']}", {}).get("status") == "ok")
    print(f"{len(tasks)} new calls to make ({n_cached_ok} rows already cached ok, skipped)")

    t_start = time.time()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(call_one, client, model, row): (model, row, key) for model, row, key in tasks}
        done = 0
        in_tok = out_tok = think_tok = 0
        for fut in as_completed(futures):
            model, row, key = futures[fut]
            done += 1
            try:
                out = fut.result()
                cache[key] = out
                u = out.get("usage")
                if u:
                    in_tok += u["input_tokens"]; out_tok += u["output_tokens"]; think_tok += u["thinking_tokens"]
            except APIStatusError as e:
                print(f"  [{done}/{len(tasks)}] {key}: API error {e.status_code}: {e.message}")
                cache[key] = {"status": "error", "message": str(e)}
            except Exception as e:
                print(f"  [{done}/{len(tasks)}] {key}: {type(e).__name__}: {e}")
                cache[key] = {"status": "error", "message": str(e)}
            if done % 20 == 0 or done == len(tasks):
                elapsed = time.time() - t_start
                print(f"  {done}/{len(tasks)} done ({elapsed:.0f}s elapsed, in={in_tok} out={out_tok} think={think_tok} tok so far)")
    t_end = time.time()
    save_cache(cache)
    print(f"\nwall time for {len(tasks)} new calls: {t_end - t_start:.1f}s")

    for model in MODELS:
        for row in rows:
            key = f"{model}|{row['project']}|{row['nl_row']}"
            entry = cache.get(key)
            if entry is None or entry.get("status") != "ok":
                n_failed[model] += 1
                continue
            results[model].append({**row, "verdict": entry["verdict"]})

    for model in MODELS:
        out_path = config.DATA_DIR / f"claude_verdicts_{model.replace('-', '_')}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in results[model]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{model}: wrote {len(results[model])} verdict rows -> {out_path} ({n_failed[model]} failed)")

    return results


def score(model, verdict_rows, project):
    gray_tp = gray_fp = gray_fn = 0
    for row in verdict_rows:
        for c, v in zip(row["candidates"], row["verdict"]["candidates"]):
            if v["verdict"] == "match":
                if c["is_true_local_match"]:
                    gray_tp += 1
                else:
                    gray_fp += 1
            elif c["is_true_local_match"]:
                gray_fn += 1

    accept_df = pd.read_csv(config.DATA_DIR / "accept_tier.csv")
    accept_proj = accept_df[accept_df["project"] == project]
    accept_tp = int(accept_proj["is_true_local_match"].sum())
    accept_fp = len(accept_proj) - accept_tp

    truth = load_npz(project)["truth"]
    n_true_edges = sum(len(m) for m in truth)

    tp = accept_tp + gray_tp
    fp = accept_fp + gray_fp
    n_pred = tp + fp
    precision = tp / n_pred if n_pred else float("nan")
    recall = tp / n_true_edges if n_true_edges else float("nan")
    gray_precision = gray_tp / (gray_tp + gray_fp) if (gray_tp + gray_fp) else float("nan")

    print(
        f"{model:20s} gray: tp={gray_tp:3d} fp={gray_fp:3d} fn={gray_fn:3d} "
        f"precision={gray_precision:.4f}  |  combined: tp={tp:3d} fp={fp:3d} "
        f"precision={precision:.4f} recall={recall:.4f} (true_edges={n_true_edges})"
    )
    return dict(model=model, gray_tp=gray_tp, gray_fp=gray_fp, gray_fn=gray_fn,
                gray_precision=gray_precision, tp=tp, fp=fp, precision=precision, recall=recall)


OPUS5_INPUT_PER_MTOK = 5.00
OPUS5_OUTPUT_PER_MTOK = 25.00  # thinking tokens are billed as output tokens, no separate rate


def usage_report(model):
    """Sums usage across every cached row for `model`, regardless of which run
    produced it. Rows cached before usage capture was added (e.g. the earlier
    pfr-only comparison) have no usage recorded; those are counted separately
    and their token cost is extrapolated from the rows that do have usage, so
    a rerun that reuses old cache entries doesn't silently under-report cost."""
    cache = load_cache()
    with_usage, without_usage = 0, 0
    in_tok = out_tok = 0
    for key, entry in cache.items():
        if not key.startswith(f"{model}|") or entry.get("status") != "ok":
            continue
        u = entry.get("usage")
        if u:
            with_usage += 1
            in_tok += u["input_tokens"]; out_tok += u["output_tokens"]
        else:
            without_usage += 1
    if with_usage == 0:
        return
    avg_in, avg_out = in_tok / with_usage, out_tok / with_usage
    est_in = in_tok + avg_in * without_usage
    est_out = out_tok + avg_out * without_usage
    cost = est_in / 1e6 * OPUS5_INPUT_PER_MTOK + est_out / 1e6 * OPUS5_OUTPUT_PER_MTOK
    print(f"\n=== {model} token/cost report ===")
    print(f"rows with logged usage: {with_usage}  |  rows without (cache predates usage capture, cost extrapolated): {without_usage}")
    print(f"measured: input={in_tok} output={out_tok}")
    if without_usage:
        print(f"extrapolated total (incl. {without_usage} unlogged rows @ avg {avg_in:.0f} in / {avg_out:.0f} out tok/row): "
              f"input~{est_in:.0f} output~{est_out:.0f}")
    print(f"cost @ ${OPUS5_INPUT_PER_MTOK}/${OPUS5_OUTPUT_PER_MTOK} per 1M (on-demand, no batch discount available on Vertex): ${cost:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = load_rows()
    print(f"loaded {len(rows)} gray-zone rows for project={PROJECT_FILTER or 'ALL'}")

    results = run(rows, PROJECT_FILTER, args.dry_run)
    if args.dry_run:
        return

    print("\n=== Claude models, per project ===")
    projects = sorted({r["project"] for r in rows})
    for model in MODELS:
        rows_by_project = {}
        for r in results[model]:
            rows_by_project.setdefault(r["project"], []).append(r)
        for project in projects:
            score(model, rows_by_project.get(project, []), project)

    for model in MODELS:
        usage_report(model)


if __name__ == "__main__":
    main()
