# -*- coding: utf-8 -*-
"""Reshapes all nine version×arm combinations' raw Vertex Batch API output
(`data/batch_output_restproj/{version}_{arm}/*.jsonl`) into the row shape
`evaluate_llm_blueprint.py` expects, for the sphere-eversion/flt/
brownian-motion scope (per user instruction 2026-08-10).

Versions 1 and 2 share the same response shape
(`overall_verdict`/`missing_content_note`/`candidates`) - written straight
through after a structural check. Version 3's response
(`verdicts`/`formalizes`) goes through `build_verdicts_from_v3.py`'s
`reshape_verdict()` first, same as the original run's
`build_verdicts_from_batch_v2v3.py`.

Joins each prediction back to its source row in
`data/candidates/candidates_{arm}_sphereeversion-flt-brownianmotion_20260810.jsonl`
via the `id` field (`version|arm|project|nl_id`) to recover `nl_text`,
`true_fl_idx`, and each candidate's `fl_idx`/`retrieval_rank`/`cos`/etc.

Writes
`data/verdicts/llm_blueprint_verdicts_{version}_{arm}_sphereeversion-flt-brownianmotion_{RUN_DATE}_gemini-3.1-pro-preview.jsonl`
per version/arm.

    python build_verdicts_from_batch_restproj.py --run-date 20260810
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_verdicts_from_v3 import reshape_verdict

DATA_DIR = Path(__file__).resolve().parent / "data"
CANDIDATES_DIR = DATA_DIR / "candidates"
VERDICTS_DIR = DATA_DIR / "verdicts"
BATCH_OUTPUT_DIR = DATA_DIR / "batch_output_restproj"

PROJECTS_LABEL = "sphereeversion-flt-brownianmotion"
MODEL_LABEL = "gemini-3.1-pro-preview"
CANDIDATES_RUN_DATE = "20260810"
VERSIONS = ["v1", "v2", "v3"]
ARMS = ["random", "ranked", "ranked_cosine"]
DATASET_FILES = {
    arm: f"candidates_{arm}_{PROJECTS_LABEL}_{CANDIDATES_RUN_DATE}.jsonl" for arm in ARMS
}


def load_rows_by_key(dataset_file: str) -> dict[tuple[str, str], dict]:
    rows = {}
    with open(CANDIDATES_DIR / dataset_file, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows[(row["project"], row["nl_id"])] = row
    return rows


def parse_id(request_id: str) -> tuple[str, str, str, str]:
    version, arm, project, nl_id = request_id.split("|", 3)
    return version, arm, project, nl_id


def find_output_files(out_dir: Path) -> list[Path]:
    """Vertex batch output is one or more part files under the dest prefix, not
    always a single predictable filename - collect every .jsonl file found."""
    return sorted(out_dir.glob("*.jsonl"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-date", required=True, help='e.g. "20260810" - when this batch actually ran')
    args = parser.parse_args()

    summary = []
    for version in VERSIONS:
        for arm in ARMS:
            out_dir = BATCH_OUTPUT_DIR / f"{version}_{arm}"
            files = find_output_files(out_dir)
            if not files:
                raise FileNotFoundError(f"no output files in {out_dir} - run submit_batch_jobs_restproj.py first")

            rows_by_key = load_rows_by_key(DATASET_FILES[arm])
            out_rows = []
            failed_ids = []
            structural_violation_ids = []
            total_in_tokens = 0
            total_out_tokens = 0  # candidatesTokenCount only (visible completion text)
            total_thinking_tokens = 0  # thoughtsTokenCount - billed at the OUTPUT rate too, kept
            # separate so downstream cost math can add it in explicitly rather than silently
            # (the original run's README cost figures omitted this - see combined cost doc).
            for path in files:
                for line in open(path, "r", encoding="utf-8"):
                    pred = json.loads(line)
                    if pred.get("status"):
                        failed_ids.append(pred["id"])
                        continue

                    pred_version, pred_arm, project, nl_id = parse_id(pred["id"])
                    assert pred_version == version and pred_arm == arm, pred["id"]

                    usage = pred["response"].get("usageMetadata", {})
                    total_in_tokens += usage.get("promptTokenCount", 0)
                    total_out_tokens += usage.get("candidatesTokenCount", 0)
                    total_thinking_tokens += usage.get("thoughtsTokenCount", 0)

                    row = rows_by_key[(project, nl_id)]
                    verdict_text = pred["response"]["candidates"][0]["content"]["parts"][0]["text"]
                    raw_verdict = json.loads(verdict_text)

                    if version in ("v1", "v2"):
                        if len(raw_verdict["candidates"]) != len(row["candidates"]):
                            structural_violation_ids.append(pred["id"])
                            continue
                        verdict = raw_verdict
                    else:
                        try:
                            verdict = reshape_verdict(raw_verdict, len(row["candidates"]))
                        except (ValueError, KeyError):
                            structural_violation_ids.append(pred["id"])
                            continue

                    out_rows.append({
                        "project": row["project"],
                        "nl_id": row["nl_id"],
                        "nl_text": row["nl_text"],
                        "true_fl_idx": row["true_fl_idx"],
                        "candidates": row["candidates"],
                        "verdict": verdict,
                    })

            out_path = VERDICTS_DIR / f"llm_blueprint_verdicts_{version}_{arm}_{PROJECTS_LABEL}_{args.run_date}_{MODEL_LABEL}.jsonl"
            with open(out_path, "w", encoding="utf-8") as f:
                for r in out_rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{version}/{arm}: wrote {len(out_rows)} rows to {out_path} "
                  f"({len(failed_ids)} failed, {len(structural_violation_ids)} structural violations, "
                  f"from {len(files)} output file(s)); "
                  f"tokens in={total_in_tokens} out={total_out_tokens} thinking={total_thinking_tokens}")
            summary.append({
                "version": version, "arm": arm, "n_rows": len(out_rows),
                "failed_ids": failed_ids, "structural_violation_ids": structural_violation_ids,
                "input_tokens": total_in_tokens, "output_tokens": total_out_tokens,
                "thinking_tokens": total_thinking_tokens,
            })

    summary_path = DATA_DIR / "summaries" / f"batch_ingest_summary_{PROJECTS_LABEL}_{args.run_date}_{MODEL_LABEL}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote ingest summary (tokens/failures per combo) to {summary_path}")


if __name__ == "__main__":
    main()
