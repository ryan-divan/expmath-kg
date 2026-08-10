"""
Stage 4: reshapes Vertex's raw batch-output JSONL back into one row per
NL statement, joined against data/gray_zone_candidates.jsonl via the `id`
field (build_batch_requests.py's `{PROMPT_VERSION}|{project}|{nl_row}`) to
recover nl_text/already_accepted/candidates/is_true_local_match -- none of
which were sent to the model, so none of it can have leaked into the
verdict.

Expects data/batch_output/predictions.jsonl, downloaded from the Vertex
batch job's output GCS path printed by submit_batch_jobs.py. If any row
shows a non-null "status" (Vertex's per-row failure marker), it's skipped
with a warning rather than failing the whole run -- rerun those rows
separately before trusting combine_and_evaluate.py's numbers; see
../llm-matching/ordering-ablation/retry_failed_rows.py for the retry
pattern if that's needed (not yet written here -- no batch has been
submitted yet to know what actually fails).

    python build_verdicts_from_batch.py
"""
import json

import config
from build_batch_requests import PROMPT_VERSION


def load_gray_rows_by_key():
    rows = {}
    with open(config.DATA_DIR / "gray_zone_candidates.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows[(row["project"], row["nl_row"])] = row
    return rows


def parse_id(request_id: str) -> tuple[str, str, int]:
    prompt_version, project, nl_row = request_id.split("|", 2)
    return prompt_version, project, int(nl_row)


def main():
    rows_by_key = load_gray_rows_by_key()
    pred_path = config.DATA_DIR / "batch_output" / "predictions.jsonl"
    if not pred_path.exists():
        raise FileNotFoundError(f"{pred_path} missing - download the Vertex batch job's output there first")

    out_rows = []
    n_failed = 0
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            pred = json.loads(line)
            if pred.get("status"):
                n_failed += 1
                continue

            prompt_version, project, nl_row = parse_id(pred["id"])
            if prompt_version != PROMPT_VERSION:
                raise ValueError(f"unexpected prompt_version {prompt_version!r} on row {pred['id']}")

            row = rows_by_key[(project, nl_row)]
            verdict_text = pred["response"]["candidates"][0]["content"]["parts"][0]["text"]
            verdict = json.loads(verdict_text)
            if len(verdict["candidates"]) != len(row["candidates"]):
                raise ValueError(
                    f"row {pred['id']} has {len(verdict['candidates'])} candidate verdicts, "
                    f"expected {len(row['candidates'])}"
                )
            out_rows.append({**row, "verdict": verdict})

    if n_failed:
        print(f"WARNING: {n_failed} rows failed and were skipped -- rerun those before trusting the final scoring")

    out_path = config.DATA_DIR / "gray_zone_verdicts.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(out_rows)} verdict rows -> {out_path}")


if __name__ == "__main__":
    main()
