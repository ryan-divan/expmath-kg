# -*- coding: utf-8 -*-
"""Resumes polling the six already-submitted v2/v3 batch jobs (job names
hardcoded below from submit_batch_jobs_v2v3.py's log - that script's own
polling loop died mid-run on a transient DNS error, but the jobs themselves
keep running server-side regardless) and downloads outputs once each
reaches a terminal state.

    python poll_and_download_v2v3.py
"""
import time
from pathlib import Path

import dotenv
from google import genai
from google.cloud import storage
from google.genai.types import HttpOptions

ENV_PATH = Path(__file__).resolve().parents[3] / ".env"

BUCKET_NAME = "brcl-cstm-r-seas-cs-alpha-llm-ordering-ablation"
MODEL_LOCATION = "global"

DATA_DIR = Path(__file__).resolve().parent / "data"
BATCH_OUTPUT_DIR = DATA_DIR / "batch_output_v2v3"

JOB_NAMES = {
    ("v2", "random"): "projects/28872597048/locations/global/batchPredictionJobs/5632216152567447552",
    ("v2", "ranked"): "projects/28872597048/locations/global/batchPredictionJobs/6163640908597166080",
    ("v2", "ranked_cosine"): "projects/28872597048/locations/global/batchPredictionJobs/6785137657174294528",
    ("v3", "random"): "projects/28872597048/locations/global/batchPredictionJobs/9090980666387988480",
    ("v3", "ranked"): "projects/28872597048/locations/global/batchPredictionJobs/7219735021215547392",
    ("v3", "ranked_cosine"): "projects/28872597048/locations/global/batchPredictionJobs/6319015095741448192",
}

POLL_SECONDS = 20
MAX_RETRIES_PER_POLL = 5
TERMINAL_STATES = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_PAUSED"}


def download_prefix(bucket: storage.Bucket, prefix: str, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for blob in bucket.list_blobs(prefix=prefix):
        if blob.name.endswith("/"):
            continue
        dest = out_dir / Path(blob.name).name
        blob.download_to_filename(str(dest))
        written.append(dest)
    return written


def get_with_retry(client: genai.Client, name: str):
    last_err = None
    for attempt in range(MAX_RETRIES_PER_POLL):
        try:
            return client.batches.get(name=name)
        except Exception as e:  # noqa: BLE001 - transient network errors, retry with backoff
            last_err = e
            time.sleep(min(2 ** attempt, 30))
    raise last_err


def main():
    dotenv.load_dotenv(ENV_PATH)
    project = dotenv.get_key(ENV_PATH, "GOOGLE_CLOUD_PROJECT")

    genai_client = genai.Client(
        vertexai=True, project=project, location=MODEL_LOCATION,
        http_options=HttpOptions(api_version="v1", timeout=120_000),
    )
    storage_client = storage.Client(project=project)
    bucket = storage_client.bucket(BUCKET_NAME)

    pending = dict(JOB_NAMES)
    final_states = {}
    create_times = {}
    while pending:
        for key, job_name in list(pending.items()):
            job = get_with_retry(genai_client, job_name)
            state = str(job.state)
            if state in TERMINAL_STATES:
                final_states[key] = state
                create_times[key] = str(job.create_time)
                del pending[key]
                print(f"{key[0]}/{key[1]}: {state} (created {job.create_time})")
        if pending:
            print(f"  ... {len(pending)}/6 still running: {sorted(f'{k[0]}/{k[1]}' for k in pending)}")
            time.sleep(POLL_SECONDS)

    print("\nfinal states:", {f"{k[0]}/{k[1]}": v for k, v in final_states.items()})
    failed = [k for k, v in final_states.items() if v != "JOB_STATE_SUCCEEDED"]
    if failed:
        print(f"\nWARNING: {len(failed)} job(s) did not succeed: {failed} - downloading whatever output exists anyway.")

    print("\ndownloading outputs...")
    for (version, arm), job_name in JOB_NAMES.items():
        prefix = f"output/v2v3/{version}_{arm}/"
        out_dir = BATCH_OUTPUT_DIR / f"{version}_{arm}"
        written = download_prefix(bucket, prefix, out_dir)
        print(f"{version}/{arm}: downloaded {len(written)} file(s) to {out_dir}")


if __name__ == "__main__":
    main()
