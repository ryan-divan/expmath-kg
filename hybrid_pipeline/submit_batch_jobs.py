"""
Stage 3: submits data/batch_requests.jsonl as a Vertex AI Batch job -- the
actual paid step. Do not run for real without checking in first; always
run with --dry-run first to confirm the GCS paths/job config look right.

Same shape as ../llm-matching/ordering-ablation/submit_batch_jobs.py:
creates the GCS bucket if missing (30-day auto-delete lifecycle -- this is
transient staging, not something that should accumulate storage cost),
uploads the input file, submits one batch job. MODEL_LOCATION is
hardcoded to "global" for the same reason as that script documents:
gemini-3.1-pro-preview is not served regionally for this project as of
that script's writing.

Batch jobs are asynchronous (Google states up to ~24h turnaround) -- this
only submits and prints the job name; poll with
`client.batches.get(name=...)` or the Vertex console, then download the
output JSONL to data/batch_output/predictions.jsonl for
build_verdicts_from_batch.py.

    python submit_batch_jobs.py            # create bucket if needed, upload, submit
    python submit_batch_jobs.py --dry-run  # print planned GCS paths/job config, no API calls
"""
import argparse

import config
import dotenv
from google import genai
from google.cloud import storage
from google.genai.types import CreateBatchJobConfig, HttpOptions

ENV_PATH = config.REPO_ROOT / ".env"
BUCKET_NAME = "brcl-cstm-r-seas-cs-alpha-llm-hybrid-pipeline"  # change if it collides or you prefer an existing bucket
BUCKET_LIFECYCLE_DAYS = 30
# Hardcoded rather than read from .env's GOOGLE_CLOUD_LOCATION (us-west4):
# the project's gcp.resourceLocations org policy rejects bucket creation
# there. US-CENTRAL1 matches the project's other GCS buckets (e.g.
# ../llm-matching/baselines' brcl-cstm-r-seas-cs-alpha-llm-ordering-ablation).
BUCKET_LOCATION = "US-CENTRAL1"
MODEL_LOCATION = "global"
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="print planned GCS paths/job config, no API calls")
    args = parser.parse_args()

    project, location = load_gcp_config()
    print(f"project={project} bucket_location={location} model={MODEL} model_location={MODEL_LOCATION}")

    src_path = config.DATA_DIR / "batch_requests.jsonl"
    if not src_path.exists():
        raise FileNotFoundError(f"{src_path} missing - run build_batch_requests.py first")

    dest_uri = f"gs://{BUCKET_NAME}/output/"
    if args.dry_run:
        print(f"[dry-run] would upload {src_path} -> gs://{BUCKET_NAME}/input/batch_requests.jsonl, dest {dest_uri}")
        return

    storage_client = storage.Client(project=project)
    bucket = ensure_bucket(storage_client, BUCKET_NAME, BUCKET_LOCATION)
    blob = bucket.blob("input/batch_requests.jsonl")
    blob.upload_from_filename(str(src_path))
    src_uri = f"gs://{bucket.name}/input/batch_requests.jsonl"

    genai_client = genai.Client(
        vertexai=True, project=project, location=MODEL_LOCATION,
        http_options=HttpOptions(api_version="v1", timeout=120_000),
    )
    job = genai_client.batches.create(model=MODEL, src=src_uri, config=CreateBatchJobConfig(dest=dest_uri))
    print(f"submitted job {job.name} (state={job.state}) src={src_uri} dest={dest_uri}")


if __name__ == "__main__":
    main()
