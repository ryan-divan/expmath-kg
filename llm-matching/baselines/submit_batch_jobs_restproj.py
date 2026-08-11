# -*- coding: utf-8 -*-
"""Uploads `data/batch_requests_restproj/batch_requests_{v1,v2,v3}_{arm}.jsonl`
to GCS, submits all NINE as Vertex AI Batch jobs, polls until every job
reaches a terminal state, and downloads each job's output back to
`data/batch_output_restproj/{version}_{arm}/`.

Extends the carleson/ergodic-theory/pfr run to sphere-eversion, flt,
brownian-motion (per user instruction 2026-08-10) - reuses the same bucket
the original v1 Gemini run created
(`gs://brcl-cstm-r-seas-cs-alpha-llm-ordering-ablation`, `us-central1`,
30-day auto-delete lifecycle) under a new `restproj/` GCS prefix so it
can't collide with the original run's `input/`/`output/v2v3/` objects.
`MODEL_LOCATION = "global"` for the same reason as every prior run:
`gemini-3.1-pro-preview` isn't served in `us-central1` yet.

Reads `GOOGLE_CLOUD_PROJECT`/`GOOGLE_CLOUD_LOCATION` from `g.mathlib/.env`
(python-dotenv), same as `submit_batch_jobs_v2v3.py`.

    python submit_batch_jobs_restproj.py             # upload, submit, poll, download all 9
    python submit_batch_jobs_restproj.py --dry-run   # print planned GCS paths only
"""
import argparse
import json
import time
from pathlib import Path

import dotenv
from google import genai
from google.cloud import storage
from google.genai.types import CreateBatchJobConfig, HttpOptions

ENV_PATH = Path(__file__).resolve().parents[3] / ".env"  # g.mathlib/.env

BUCKET_NAME = "brcl-cstm-r-seas-cs-alpha-llm-ordering-ablation"
MODEL_LOCATION = "global"
MODEL = "gemini-3.1-pro-preview"

DATA_DIR = Path(__file__).resolve().parent / "data"
BATCH_REQUESTS_DIR = DATA_DIR / "batch_requests_restproj"
BATCH_OUTPUT_DIR = DATA_DIR / "batch_output_restproj"

VERSIONS = ["v1", "v2", "v3"]
ARMS = ["random", "ranked", "ranked_cosine"]
JOBS = [(v, a) for v in VERSIONS for a in ARMS]

POLL_SECONDS = 20
TERMINAL_STATES = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_PAUSED"}


def load_gcp_config() -> tuple[str, str]:
    dotenv.load_dotenv(ENV_PATH)
    project = dotenv.get_key(ENV_PATH, "GOOGLE_CLOUD_PROJECT")
    location = dotenv.get_key(ENV_PATH, "GOOGLE_CLOUD_LOCATION")
    if not project or not location:
        raise RuntimeError(f"GOOGLE_CLOUD_PROJECT/GOOGLE_CLOUD_LOCATION not found in {ENV_PATH}")
    return project, location


def upload(bucket: storage.Bucket, version: str, arm: str) -> str:
    local_path = BATCH_REQUESTS_DIR / f"batch_requests_{version}_{arm}.jsonl"
    blob_name = f"input/restproj/batch_requests_{version}_{arm}.jsonl"
    bucket.blob(blob_name).upload_from_filename(str(local_path))
    return f"gs://{bucket.name}/{blob_name}"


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--download-only", action="store_true",
                         help="skip submit/poll entirely - the jobs already succeeded "
                              "(GCS output already exists), just download it")
    args = parser.parse_args()

    if args.download_only:
        project, location = load_gcp_config()
        storage_client = storage.Client(project=project)
        bucket = storage_client.bucket(BUCKET_NAME)
        for version, arm in JOBS:
            prefix = f"output/restproj/{version}_{arm}/"
            out_dir = BATCH_OUTPUT_DIR / f"{version}_{arm}"
            written = download_prefix(bucket, prefix, out_dir)
            print(f"{version}/{arm}: downloaded {len(written)} file(s) to {out_dir}")
        return

    project, location = load_gcp_config()
    print(f"project={project} bucket_location={location} model={MODEL} model_location={MODEL_LOCATION}")

    for version, arm in JOBS:
        src_path = BATCH_REQUESTS_DIR / f"batch_requests_{version}_{arm}.jsonl"
        if not src_path.exists():
            raise FileNotFoundError(f"{src_path} missing - run build_batch_requests_restproj.py first")

    if args.dry_run:
        for version, arm in JOBS:
            print(f"[dry-run] {version}/{arm}: would upload "
                  f"{BATCH_REQUESTS_DIR / f'batch_requests_{version}_{arm}.jsonl'} -> "
                  f"gs://{BUCKET_NAME}/input/restproj/batch_requests_{version}_{arm}.jsonl, "
                  f"dest gs://{BUCKET_NAME}/output/restproj/{version}_{arm}/")
        return

    storage_client = storage.Client(project=project)
    bucket = storage_client.bucket(BUCKET_NAME)
    if not bucket.exists():
        raise RuntimeError(f"bucket gs://{BUCKET_NAME} does not exist - expected it from the v1 run")

    genai_client = genai.Client(
        vertexai=True, project=project, location=MODEL_LOCATION,
        http_options=HttpOptions(api_version="v1", timeout=120_000),
    )

    jobs = {}
    for version, arm in JOBS:
        src_uri = upload(bucket, version, arm)
        dest_uri = f"gs://{BUCKET_NAME}/output/restproj/{version}_{arm}/"
        job = genai_client.batches.create(model=MODEL, src=src_uri, config=CreateBatchJobConfig(dest=dest_uri))
        jobs[(version, arm)] = job.name
        print(f"{version}/{arm}: submitted job {job.name} (state={job.state}) src={src_uri} dest={dest_uri}")

    print("\npolling until all jobs reach a terminal state...")
    pending = dict(jobs)
    final_states = {}
    while pending:
        time.sleep(POLL_SECONDS)
        for key, job_name in list(pending.items()):
            job = genai_client.batches.get(name=job_name)
            # job.state stringifies as "JobState.JOB_STATE_SUCCEEDED" (enum repr,
            # not the bare value) - strip the prefix so it actually matches
            # TERMINAL_STATES, or this loop spins forever even after the job succeeds.
            state = str(job.state).rsplit(".", 1)[-1]
            if state in TERMINAL_STATES:
                final_states[key] = state
                del pending[key]
                print(f"{key[0]}/{key[1]}: {state}")
        if pending:
            print(f"  ... {len(pending)}/9 still running: {sorted(f'{k[0]}/{k[1]}' for k in pending)}")

    print("\nfinal states:", {f"{k[0]}/{k[1]}": v for k, v in final_states.items()})

    failed = [k for k, v in final_states.items() if v != "JOB_STATE_SUCCEEDED"]
    if failed:
        print(f"\nWARNING: {len(failed)} job(s) did not succeed: {failed} - downloading whatever output exists anyway.")

    print("\ndownloading outputs...")
    for version, arm in JOBS:
        prefix = f"output/restproj/{version}_{arm}/"
        out_dir = BATCH_OUTPUT_DIR / f"{version}_{arm}"
        written = download_prefix(bucket, prefix, out_dir)
        print(f"{version}/{arm}: downloaded {len(written)} file(s) to {out_dir}")


if __name__ == "__main__":
    main()
