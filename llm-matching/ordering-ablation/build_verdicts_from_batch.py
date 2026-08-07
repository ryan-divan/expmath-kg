"""Reshapes each arm's `data/batch_output/predictions_{arm}_patched.jsonl`
(Vertex's raw batch-output shape - one `json.loads()` away from the actual
verdict, see retry_failed_rows.py's docstring) back into the row shape
`../evaluate_llm_blueprint.py` expects: one row per NL statement with
`project`/`nl_id`/`nl_text`/`true_fl_idx`/`candidates`/`verdict`.

Joins each prediction back to its source row in `data/candidates_{arm}.jsonl`
via the `id` field (`arm|prompt_version|project|nl_id`, set by
build_batch_requests.py) to recover `nl_text`, `true_fl_idx`, and each
candidate's `fl_idx`/`retrieval_rank`/`cos`/etc. - none of which were sent
to the model, so none of it can have leaked into the verdict.

Candidate order: `row["candidates"]` is already in the exact order shown to
the LLM (build_ordering_datasets.py assigns `position` to match array index
+1, including after arm 1's shuffle) - so zipping `row["candidates"]` with
`verdict["candidates"]` by array index (not by matching `position` values)
is correct and is exactly what evaluate_llm_blueprint.py's `slot_labels()`
already does.

Writes `data/llm_blueprint_verdicts_{arm}.jsonl` per arm - same filename
convention as the original run's `../data/llm_blueprint_verdicts.jsonl`,
just suffixed per arm.

    python build_verdicts_from_batch.py
"""
import json
from pathlib import Path

import build_batch_requests as bbr

DATA_DIR = Path(__file__).resolve().parent / "data"
BATCH_OUTPUT_DIR = DATA_DIR / "batch_output"

ARMS = ["random", "ranked", "ranked_cosine"]


def load_rows_by_key(dataset_file: str) -> dict[tuple[str, str], dict]:
    rows = {}
    with open(DATA_DIR / dataset_file, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows[(row["project"], row["nl_id"])] = row
    return rows


def parse_id(request_id: str) -> tuple[str, str, str, str]:
    arm, prompt_version, project, nl_id = request_id.split("|", 3)
    return arm, prompt_version, project, nl_id


def main():
    for arm in ARMS:
        rows_by_key = load_rows_by_key(bbr.DATASET_FILES[arm])
        pred_path = BATCH_OUTPUT_DIR / f"predictions_{arm}_patched.jsonl"

        out_rows = []
        for line in open(pred_path, "r", encoding="utf-8"):
            pred = json.loads(line)
            if pred.get("status"):
                raise RuntimeError(f"{arm}: row {pred['id']} still failed - rerun retry_failed_rows.py first")

            _, prompt_version, project, nl_id = parse_id(pred["id"])
            if prompt_version != bbr.PROMPT_VERSION[arm]:
                raise ValueError(f"{arm}: unexpected prompt_version {prompt_version!r} on row {pred['id']}")

            row = rows_by_key[(project, nl_id)]
            verdict_text = pred["response"]["candidates"][0]["content"]["parts"][0]["text"]
            verdict = json.loads(verdict_text)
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

        out_path = DATA_DIR / f"llm_blueprint_verdicts_{arm}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{arm}: wrote {len(out_rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
