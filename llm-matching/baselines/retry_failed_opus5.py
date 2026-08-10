# -*- coding: utf-8 -*-
"""Retries the handful of rows that failed in call_opus5_max.py's full run
(transient network errors, not request-format problems) and writes
predictions_{arm}_patched.jsonl - the original 1000 rows with failures
filled in, mirroring ../retry_failed_rows.py's pattern for the Gemini run."""
import json
from pathlib import Path

from anthropic import AnthropicVertex

from call_opus5_max import PROJECT, REGION, DATASET_FILES, OUT_DIR, DATA_DIR, CANDIDATES_DIR, call_one, load_cache, save_cache

client = AnthropicVertex(project_id=PROJECT, region=REGION)

for arm, dataset_file in DATASET_FILES.items():
    pred_path = OUT_DIR / f"predictions_{arm}.jsonl"
    with open(pred_path, "r", encoding="utf-8") as f:
        results = [json.loads(line) for line in f]

    failed_idx = [i for i, r in enumerate(results) if r["error"]]
    if not failed_idx:
        continue

    with open(CANDIDATES_DIR / dataset_file, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    cache = load_cache(arm)
    print(f"[{arm}] retrying {len(failed_idx)} failed rows")
    for i in failed_idx:
        row = rows[i]
        result = call_one(client, arm, row)
        results[i] = result
        cache[result["id"]] = result
        status = "ok" if not result["error"] else f"still failing: {result['error'][:120]}"
        print(f"  {row['nl_id']}: {status}")
    save_cache(arm, cache)

    still_failed = sum(1 for r in results if r["error"])
    patched_path = OUT_DIR / f"predictions_{arm}_patched.jsonl"
    with open(patched_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{arm}] wrote {patched_path} - {still_failed} still failing")
