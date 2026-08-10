# -*- coding: utf-8 -*-
"""Retries whatever rows in `data/batch_output_v2v3/{version}_{arm}/*.jsonl`
have a non-null `status` (transient batch-serving errors, e.g. the
"TPU device returned error... Op 'Decode'" hiccup seen in every Gemini
batch run so far in this folder - not a request-format problem) against the
SAME model/location synchronously, and patches the fix back into the
downloaded output file in place.

Rebuilds each failed row's exact request via build_batch_requests_v2v3.py's
own v2_request()/v3_request() (not re-derived), so the retried call is
byte-identical to what the batch job would have sent.

    python retry_failed_v2v3.py
"""
import glob
import json
from pathlib import Path

import dotenv
from google import genai
from google.genai import types
from google.genai.types import HttpOptions

import build_batch_requests_v2v3 as bbr

ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
MODEL_LOCATION = "global"

DATA_DIR = Path(__file__).resolve().parent / "data"
CANDIDATES_DIR = DATA_DIR / "candidates"
BATCH_OUTPUT_DIR = DATA_DIR / "batch_output_v2v3"

def _schema(d: dict) -> types.Schema:
    """Vertex-style JSON schema dict (OBJECT/STRING/ARRAY/INTEGER, "nullable": true)
    -> types.Schema, recursively. types.Schema.from_json_schema expects a JSONSchema
    pydantic model, not a plain dict, so this builds one directly instead."""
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
    return {
        "candidates": [{"content": {"parts": [{"text": response.text}], "role": "model"}}],
        "modelVersion": bbr.MODEL,
        "usageMetadata": {},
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
