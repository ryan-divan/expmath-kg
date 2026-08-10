# -*- coding: utf-8 -*-
"""Reshapes prompt versions 2 and 3's raw Vertex Batch API output
(`data/batch_output_v2v3/{version}_{arm}/*.jsonl` - Vertex's raw batch-output
shape, response text one `json.loads()` away from the actual verdict, same
as the original v1 Gemini run's `build_verdicts_from_batch.py`) into the row
shape `evaluate_llm_blueprint.py` expects.

Version 2's response is already in that shape
(`overall_verdict`/`missing_content_note`/`candidates`) - written straight
through. Version 3's response (`verdicts`/`formalizes`, no overall_verdict
concept) goes through `build_verdicts_from_v3.py`'s `reshape_verdict()`
first.

Joins each prediction back to its source row in
`data/candidates/candidates_{arm}_carleson-ergodictheory-pfr_20260806.jsonl` via the
`id` field (`version|arm|project|nl_id`, set by
`build_batch_requests_v2v3.py`) to recover `nl_text`, `true_fl_idx`, and
each candidate's `fl_idx`/`retrieval_rank`/`cos`/etc. - none of which were
sent to the model.

Writes `data/verdicts/llm_blueprint_verdicts_{version}_{arm}_carleson-ergodictheory-pfr_{RUN_DATE}_gemini-3.1-pro-preview.jsonl`
per version/arm.

    python build_verdicts_from_batch_v2v3.py --run-date 20260807
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_verdicts_from_v3 import reshape_verdict

DATA_DIR = Path(__file__).resolve().parent / "data"
CANDIDATES_DIR = DATA_DIR / "candidates"
VERDICTS_DIR = DATA_DIR / "verdicts"
BATCH_OUTPUT_DIR = DATA_DIR / "batch_output_v2v3"

PROJECTS_LABEL = "carleson-ergodictheory-pfr"
MODEL_LABEL = "gemini-3.1-pro-preview"
VERSIONS = ["v2", "v3"]
ARMS = ["random", "ranked", "ranked_cosine"]
DATASET_FILES = {
    "random": f"candidates_random_{PROJECTS_LABEL}_20260806.jsonl",
    "ranked": f"candidates_ranked_{PROJECTS_LABEL}_20260806.jsonl",
    "ranked_cosine": f"candidates_ranked_cosine_{PROJECTS_LABEL}_20260806.jsonl",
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
    parser.add_argument("--run-date", required=True, help='e.g. "20260807" - when this batch actually ran')
    args = parser.parse_args()

    for version in VERSIONS:
        for arm in ARMS:
            out_dir = BATCH_OUTPUT_DIR / f"{version}_{arm}"
            files = find_output_files(out_dir)
            if not files:
                raise FileNotFoundError(f"no output files in {out_dir} - run submit_batch_jobs_v2v3.py first")

            rows_by_key = load_rows_by_key(DATASET_FILES[arm])
            out_rows = []
            n_failed = 0
            n_structural_violation = 0
            for path in files:
                for line in open(path, "r", encoding="utf-8"):
                    pred = json.loads(line)
                    if pred.get("status"):
                        n_failed += 1
                        continue

                    pred_version, pred_arm, project, nl_id = parse_id(pred["id"])
                    assert pred_version == version and pred_arm == arm, pred["id"]

                    row = rows_by_key[(project, nl_id)]
                    verdict_text = pred["response"]["candidates"][0]["content"]["parts"][0]["text"]
                    raw_verdict = json.loads(verdict_text)

                    if version == "v2":
                        if len(raw_verdict["candidates"]) != len(row["candidates"]):
                            n_structural_violation += 1
                            continue
                        verdict = raw_verdict
                    else:
                        try:
                            verdict = reshape_verdict(raw_verdict, len(row["candidates"]))
                        except ValueError:
                            n_structural_violation += 1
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
                  f"({n_failed} failed, {n_structural_violation} structural violations, "
                  f"from {len(files)} output file(s))")


if __name__ == "__main__":
    main()
