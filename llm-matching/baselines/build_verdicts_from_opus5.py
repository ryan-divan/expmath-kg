# -*- coding: utf-8 -*-
"""Reshapes each arm's `data/opus5_max_output/predictions_{arm}[_patched].jsonl`
(call_opus5_max.py's output shape - verdict already JSON-parsed, unlike
Vertex's raw Gemini batch-output rows which build_verdicts_from_batch.py has
to pull out of response.candidates[0].content.parts[0].text) into the row
shape ../evaluate_llm_blueprint.py expects: one row per NL statement with
project/nl_id/nl_text/true_fl_idx/candidates/verdict.

Joins each prediction back to its source row in
data/candidates/candidates_{arm}.jsonl via (project, nl_id) to recover
nl_text and each candidate's fl_idx/retrieval_rank/cos/etc. - same join key
and rationale as build_verdicts_from_batch.py.

Uses predictions_{arm}_patched.jsonl when it exists (ranked_cosine, whose 6
transient failures were retried by retry_failed_opus5.py), else the
unpatched predictions_{arm}.jsonl (random, ranked - both already 0 errors).

Writes data/verdicts/llm_blueprint_verdicts_{arm}_carleson-ergodictheory-pfr_20260807_claude-opus-5-max.jsonl
per arm - labeled with projects/date/model so it never collides with the
Gemini run's llm_blueprint_verdicts_{arm}_carleson-ergodictheory-pfr_20260806_gemini-3.1-pro-preview.jsonl.

    python build_verdicts_from_opus5.py
"""
import json
from pathlib import Path

from call_opus5_max import DATASET_FILES, OUT_DIR, DATA_DIR, CANDIDATES_DIR, PROMPT_VERSION, PROJECTS_LABEL

ARMS = ["random", "ranked", "ranked_cosine"]
RUN_DATE = "20260807"
MODEL_LABEL = "claude-opus-5-max"
VERDICTS_DIR = DATA_DIR / "verdicts"


def load_rows_by_key(dataset_file: str) -> dict:
    rows = {}
    with open(CANDIDATES_DIR / dataset_file, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows[(row["project"], row["nl_id"])] = row
    return rows


def parse_id(request_id: str):
    arm, prompt_version, project, nl_id = request_id.split("|", 3)
    return arm, prompt_version, project, nl_id


def main():
    for arm in ARMS:
        rows_by_key = load_rows_by_key(DATASET_FILES[arm])
        patched_path = OUT_DIR / f"predictions_{arm}_patched.jsonl"
        pred_path = patched_path if patched_path.exists() else OUT_DIR / f"predictions_{arm}.jsonl"

        out_rows = []
        for line in open(pred_path, "r", encoding="utf-8"):
            pred = json.loads(line)
            if pred["error"]:
                raise RuntimeError(f"{arm}: row {pred['id']} still failed ({pred['error']}) - rerun retry_failed_opus5.py first")

            _, prompt_version, project, nl_id = parse_id(pred["id"])
            if prompt_version != PROMPT_VERSION[arm]:
                raise ValueError(f"{arm}: unexpected prompt_version {prompt_version!r} on row {pred['id']}")

            row = rows_by_key[(project, nl_id)]
            verdict = pred["verdict"]
            if len(verdict["candidates"]) != 10:
                raise ValueError(f"{arm}: row {pred['id']} has {len(verdict['candidates'])} candidate verdicts, expected 10")

            out_rows.append({
                "project": row["project"],
                "nl_id": row["nl_id"],
                "nl_text": row["nl_text"],
                "true_fl_idx": row["true_fl_idx"],
                "candidates": row["candidates"],
                "verdict": verdict,
            })

        out_path = VERDICTS_DIR / f"llm_blueprint_verdicts_{arm}_{PROJECTS_LABEL}_{RUN_DATE}_{MODEL_LABEL}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{arm}: wrote {len(out_rows)} rows to {out_path} (source: {pred_path.name})")


if __name__ == "__main__":
    main()
