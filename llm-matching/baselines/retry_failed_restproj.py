# -*- coding: utf-8 -*-
"""Retries whatever rows in `data/batch_output_restproj/{version}_{arm}/*.jsonl`
have a non-null `status` (transient batch-serving errors) against the SAME
model/location synchronously, and patches the fix back into the downloaded
output file in place. Same pattern as `retry_failed_v2v3.py`, extended to
all three versions (v1/v2/v3) for the restproj scope.

Rebuilds each failed row's exact request via build_batch_requests_restproj.py's
own BUILDERS (not re-derived), so the retried call is byte-identical to what
the batch job would have sent.

    python retry_failed_restproj.py
"""
import json
from pathlib import Path

import dotenv
from google import genai
from google.genai import types
from google.genai.types import HttpOptions

import build_batch_requests_restproj as bbr

ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
MODEL_LOCATION = "global"

DATA_DIR = Path(__file__).resolve().parent / "data"
CANDIDATES_DIR = DATA_DIR / "candidates"
BATCH_OUTPUT_DIR = DATA_DIR / "batch_output_restproj"


def _schema(d: dict) -> types.Schema:
    kwargs = {"type": d["type"]}
    if "enum" in d:
        kwargs["enum"] = d["enum"]
    if "nullable" in d:
        kwargs["nullable"] = d["nullable"]
    if "properties" in d:
        kwargs["properties"] = {k: _schema(v) for k, v in d["properties"].items()}
    if "items" in d:
        kwargs["items"] = _schema(d["items"])
    if "required" in d:
        kwargs["required"] = d["required"]
    return types.Schema(**kwargs)


def load_rows_by_key(dataset_file: str) -> dict[tuple[str, str], dict]:
    rows = {}
    with open(CANDIDATES_DIR / dataset_file, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows[(row["project"], row["nl_id"])] = row
    return rows


def retry_one(client: genai.Client, version: str, arm: str, row: dict) -> dict:
    req = bbr.BUILDERS[version](arm, row)
    config = types.GenerateContentConfig(
        system_instruction=req["systemInstruction"]["parts"][0]["text"],
        temperature=0,
        response_mime_type="application/json",
        response_schema=_schema(req["generationConfig"]["responseSchema"]),
    )
    contents = req["contents"][0]["parts"][0]["text"]
    response = client.models.generate_content(model=bbr.MODEL, contents=contents, config=config)
    json.loads(response.text)  # validate parseable before accepting
    usage = {}
    if response.usage_metadata:
        usage = {
            "promptTokenCount": response.usage_metadata.prompt_token_count or 0,
            "candidatesTokenCount": response.usage_metadata.candidates_token_count or 0,
            "thoughtsTokenCount": response.usage_metadata.thoughts_token_count or 0,
        }
    return {
        "candidates": [{"content": {"parts": [{"text": response.text}], "role": "model"}}],
        "modelVersion": bbr.MODEL,
        "usageMetadata": usage,
    }


def main():
    dotenv.load_dotenv(ENV_PATH)
    project = dotenv.get_key(ENV_PATH, "GOOGLE_CLOUD_PROJECT")
    client = genai.Client(
        vertexai=True, project=project, location=MODEL_LOCATION,
        http_options=HttpOptions(api_version="v1", timeout=120_000),
    )

    for version in bbr.BUILDERS:
        for arm in bbr.ARMS:
            out_dir = BATCH_OUTPUT_DIR / f"{version}_{arm}"
            files = sorted(out_dir.glob("*.jsonl"))
            if not files:
                continue

            rows_by_key = load_rows_by_key(bbr.DATASET_FILES[arm])
            n_failed = n_recovered = 0
            for path in files:
                predictions = [json.loads(line) for line in open(path, "r", encoding="utf-8")]
                changed = False
                for p in predictions:
                    if not p.get("status"):
                        continue
                    n_failed += 1
                    pred_version, pred_arm, project_name, nl_id = p["id"].split("|", 3)
                    row = rows_by_key[(project_name, nl_id)]
                    print(f"[{version}/{arm}] retrying {p['id']}")
                    response = retry_one(client, version, arm, row)
                    p["response"] = response
                    p["status"] = ""
                    changed = True
                    n_recovered += 1
                if changed:
                    with open(path, "w", encoding="utf-8") as f:
                        for p in predictions:
                            f.write(json.dumps(p, ensure_ascii=False) + "\n")
            if n_failed:
                print(f"[{version}/{arm}] recovered {n_recovered}/{n_failed}")


if __name__ == "__main__":
    main()
