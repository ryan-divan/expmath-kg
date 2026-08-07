"""Submits the three ordering-ablation arms as Vertex AI Batch jobs - the
actual paid step. Run end to end unattended: creates the bucket if missing,
uploads the three `build_batch_requests.py` outputs, and submits all three
batch jobs.

MODEL_LOCATION is hardcoded to "global", separately from the project's
GOOGLE_CLOUD_LOCATION ("us-central1", used only for the GCS bucket).
Confirmed 2026-08-06 by smoke test: `gemini-3.1-pro-preview` returns 404
NOT_FOUND for this project in us-central1/us-east4/us-east5 but succeeds at
the `global` endpoint, including a full end-to-end test with this script's
actual system instructions/schema (not just a trivial prompt) - not an
allowlist problem, just a region the model isn't served in yet. If this
model becomes available regionally later, MODEL_LOCATION could move back to
matching GOOGLE_CLOUD_LOCATION, but there's no need to change it while
`global` already works.

Reads GOOGLE_CLOUD_PROJECT/GOOGLE_CLOUD_LOCATION directly from the repo's
own `g.mathlib/.env` (via python-dotenv) rather than importing
gda/analysis/embedding_similarity.py the way ../call_llm_blueprint_judge.py
does - that import path is currently broken anyway (gda now lives at
`g.mathlib/ignore/gda/`, not `g.mathlib/gda/`, as of a very recent
reorganization; both call_llm_blueprint_judge.py's sys.path.insert and
embedding_similarity.py's own relative ENV_PATH assume the old location).
Not fixing that shared breakage here - out of scope for this ablation - but
flagging so it doesn't surprise anyone reusing the original call script.

Batch jobs are asynchronous (Google states up to ~24h turnaround) - this
script only SUBMITS and prints job names; poll with `check_batch_jobs.py`
(not yet written - add if/when needed) or `client.batches.get(name=...)`.

Bucket: creates BUCKET_NAME below if it doesn't exist, in
GOOGLE_CLOUD_LOCATION, with a 30-day auto-delete lifecycle rule (this is
transient staging for one experiment, not something that should accumulate
storage cost indefinitely). Change BUCKET_NAME first if you'd rather point
at an existing bucket - in that case this script will just use it as-is
without touching its lifecycle config.

    python submit_batch_jobs.py            # create bucket if needed, upload, submit all 3
    python submit_batch_jobs.py --dry-run  # build GCS paths and print what would happen, no API calls
"""
import argparse
from pathlib import Path

import dotenv
from google import genai
from google.cloud import storage
from google.genai.types import CreateBatchJobConfig, HttpOptions

ENV_PATH = Path(__file__).resolve().parents[3] / ".env"  # g.mathlib/.env

BUCKET_NAME = "brcl-cstm-r-seas-cs-alpha-llm-ordering-ablation"  # change if it collides or you prefer an existing bucket
BUCKET_LIFECYCLE_DAYS = 30
MODEL_LOCATION = "global"  # Vertex AI serving location for gemini-3.1-pro-preview - see module docstring

DATA_DIR = Path(__file__).resolve().parent / "data"
BATCH_REQUESTS_DIR = DATA_DIR / "batch_requests"

ARMS = ["random", "ranked", "ranked_cosine"]
MODEL = "gemini-3.1-pro-preview"  # must match build_batch_requests.py's MODEL


def load_gcp_config() -> tuple[str, str]:
    dotenv.load_dotenv(ENV_PATH)
    project = dotenv.get_key(ENV_PATH, "GOOGLE_CLOUD_PROJECT")
    location = dotenv.get_key(ENV_PATH, "GOOGLE_CLOUD_LOCATION")
    if not project or not location:
        raise RuntimeError(f"GOOGLE_CLOUD_PROJECT/GOOGLE_CLOUD_LOCATION not found in {ENV_PATH}")
    return project, location


def ensure_bucket(storage_client: storage.Client, name: str, location: str) -> storage.Bucket:
    bucket = storage_client.bucket(name)
    if bucket.exists():
        print(f"using existing bucket gs://{name}")
        return bucket
    print(f"creating bucket gs://{name} in {location} (lifecycle: auto-delete after {BUCKET_LIFECYCLE_DAYS}d)")
    bucket = storage_client.create_bucket(name, location=location)
    bucket.add_lifecycle_delete_rule(age=BUCKET_LIFECYCLE_DAYS)
    bucket.patch()
    return bucket


def upload_arm_input(bucket: storage.Bucket, arm: str) -> str:
    local_path = BATCH_REQUESTS_DIR / f"batch_requests_{arm}.jsonl"
    blob_name = f"input/batch_requests_{arm}.jsonl"
    blob = bucket.blob(blob_name)
    blob.upload_from_filename(str(local_path))
    return f"gs://{bucket.name}/{blob_name}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="print planned GCS paths/job configs, make no API calls")
    args = parser.parse_args()

    project, location = load_gcp_config()
    print(f"project={project} bucket_location={location} model={MODEL} model_location={MODEL_LOCATION}")

    for arm in ARMS:
        src_path = BATCH_REQUESTS_DIR / f"batch_requests_{arm}.jsonl"
        if not src_path.exists():
            raise FileNotFoundError(f"{src_path} missing - run build_batch_requests.py first")

    if args.dry_run:
        for arm in ARMS:
            print(f"[dry-run] {arm}: would upload {BATCH_REQUESTS_DIR / f'batch_requests_{arm}.jsonl'} "
                  f"-> gs://{BUCKET_NAME}/input/batch_requests_{arm}.jsonl, "
                  f"dest gs://{BUCKET_NAME}/output/{arm}/")
        return

    storage_client = storage.Client(project=project)
    bucket = ensure_bucket(storage_client, BUCKET_NAME, location)

    genai_client = genai.Client(
        vertexai=True, project=project, location=MODEL_LOCATION,
        http_options=HttpOptions(api_version="v1", timeout=120_000),
    )

    for arm in ARMS:
        src_uri = upload_arm_input(bucket, arm)
        dest_uri = f"gs://{BUCKET_NAME}/output/{arm}/"
        job = genai_client.batches.create(model=MODEL, src=src_uri, config=CreateBatchJobConfig(dest=dest_uri))
        print(f"{arm}: submitted job {job.name} (state={job.state}) src={src_uri} dest={dest_uri}")


if __name__ == "__main__":
    main()
