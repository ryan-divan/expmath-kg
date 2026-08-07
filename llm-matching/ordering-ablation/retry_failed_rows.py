"""Retries the rows that failed in the 2026-08-06 batch run
(data/batch_output/predictions_{random,ranked,ranked_cosine}.jsonl - 35/3000
total, all the same transient Google-side error: "TPU device returned
error... Failed while executing Op 'Decode'", not a request-format problem
on our side) synchronously against gemini-3.1-pro-preview at the `global`
endpoint - the SAME model/location as the original batch run, so no arm
ends up mixing models. 35 rows is small enough that synchronous calls are
simpler than another batch job for such a tiny remainder.

Writes data/batch_output/predictions_{arm}_patched.jsonl per arm: the
original 1,000 rows with any still-failed row's `status`/`response`
replaced by the retry's result (or left failed, with `status` intact, if
the retry itself failed - checked with up to RETRY_ATTEMPTS attempts per
row before giving up). These patched files, not the original
predictions_{arm}.jsonl ones, are what any downstream scoring script should
read.

    python retry_failed_rows.py
"""
import json
import time
from pathlib import Path

import dotenv
from google import genai
from google.genai import types
from google.genai.types import HttpOptions

import build_batch_requests as bbr

DATA_DIR = Path(__file__).resolve().parent / "data"
BATCH_OUTPUT_DIR = DATA_DIR / "batch_output"
ENV_PATH = Path(__file__).resolve().parents[3] / ".env"  # g.mathlib/.env

MODEL_LOCATION = "global"  # must match submit_batch_jobs.py - see its docstring
RETRY_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 5

ARMS = ["random", "ranked", "ranked_cosine"]
DATASET_FILES = bbr.DATASET_FILES  # {"random": "candidates_random.jsonl", ...}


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


def retry_one(client: genai.Client, arm: str, row: dict) -> dict | None:
    req = bbr.build_request(arm, row)
    config = types.GenerateContentConfig(
        system_instruction=req["systemInstruction"]["parts"][0]["text"],
        temperature=0,
        response_mime_type="application/json",
        response_schema=bbr.RESPONSE_SCHEMA,
    )
    contents = req["contents"][0]["parts"][0]["text"]
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            response = client.models.generate_content(model=bbr.MODEL, contents=contents, config=config)
            json.loads(response.text)  # validate it's parseable before accepting
            return {
                "candidates": [{"content": {"parts": [{"text": response.text}], "role": "model"}}],
                "modelVersion": bbr.MODEL,
                "usageMetadata": {},
            }
        except Exception as e:
            print(f"  attempt {attempt}/{RETRY_ATTEMPTS} failed: {str(e)[:150]}")
            if attempt < RETRY_ATTEMPTS:
                time.sleep(RETRY_BACKOFF_SECONDS)
    return None


def main():
    dotenv.load_dotenv(ENV_PATH)
    project = dotenv.get_key(ENV_PATH, "GOOGLE_CLOUD_PROJECT")
    client = genai.Client(
        vertexai=True, project=project, location=MODEL_LOCATION,
        http_options=HttpOptions(api_version="v1", timeout=120_000),
    )

    for arm in ARMS:
        pred_path = BATCH_OUTPUT_DIR / f"predictions_{arm}.jsonl"
        rows_by_key = load_rows_by_key(DATASET_FILES[arm])

        predictions = [json.loads(l) for l in open(pred_path, "r", encoding="utf-8")]
        n_failed = sum(1 for p in predictions if p.get("status"))
        print(f"{arm}: {len(predictions)} rows, {n_failed} previously failed")

        n_recovered = 0
        n_still_failed = 0
        for p in predictions:
            if not p.get("status"):
                continue
            _, _, proj, nl_id = parse_id(p["id"])
            row = rows_by_key.get((proj, nl_id))
            if row is None:
                raise KeyError(f"no source row found for id={p['id']!r} in {DATASET_FILES[arm]}")
            print(f" retrying {p['id']}")
            response = retry_one(client, arm, row)
            if response is not None:
                p["response"] = response
                p["status"] = ""
                n_recovered += 1
            else:
                n_still_failed += 1

        out_path = BATCH_OUTPUT_DIR / f"predictions_{arm}_patched.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for p in predictions:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"{arm}: recovered {n_recovered}/{n_failed}, still failed {n_still_failed} -> wrote {out_path}")


if __name__ == "__main__":
    main()
