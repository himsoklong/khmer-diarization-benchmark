#!/usr/bin/env python3
"""
Extra baseline: pyannoteAI's commercial Precision-2 model, called via its
hosted REST API (no local weights -- this is API-only, unlike every other
script in this repo). Lets the benchmark compare community-1 (self-hosted, free), 3.1
(self-hosted, free, older) and Precision-2 (hosted, paid) side by side.

COST WARNING: Precision-2 is billed per audio-hour processed. This test
split is only ~3.45h across 7 files, but confirm current pricing on
https://www.pyannote.ai/pricing before running -- unlike every other
baseline in this repo, running this script spends real money each time.
Re-running is guarded the same way as the other other-model notebooks
(skip if experiments/<run_name>/metrics.json already exists) specifically
because of this.

API flow per file (see https://docs.pyannote.ai/ , fetched 2026-09-08):
  1. POST /v1/media/input {"url": "media://<key>"} -> presigned PUT url
  2. PUT the raw wav bytes to that presigned url
  3. POST /v1/diarize {"url": "media://<key>"} -> {"jobId": ...}
  4. Poll GET /v1/jobs/{jobId} until status is "succeeded"/"failed" (no
     webhook receiver in this batch-script context, so we poll instead)
  5. output.diarization is a list of {"speaker", "start", "end", ...} ->
     converted into a pyannote.core.Annotation for DER scoring.

I have not been able to live-test this against the real API (no network
access in the sandbox this was written in) -- the request/response shapes
above are taken directly from pyannoteAI's own docs as fetched today, not
guessed, but treat the first run as a smoke test: watch the first file's
output before letting all 7 run unattended.

Usage:
  python3 scripts/eval/other_models/precision2_zero_shot.py --api-key <key>
  # or: export PYANNOTEAI_API_KEY=<key>
"""
import argparse
import os
import sys
import time

import requests
from pyannote.core import Annotation, Segment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_test_protocol, score_and_save  # noqa: E402

API_BASE = "https://api.pyannote.ai/v1"
POLL_INTERVAL_SECS = 3.0
POLL_TIMEOUT_SECS = 600.0  # 10 min/file ceiling; raise if files are long


def _headers(api_key):
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def upload_and_diarize(audio_path, uri, api_key):
    """Runs the full upload -> submit -> poll flow for one local wav file.
    Returns the job's `output` dict (see docstring for shape).
    """
    object_key = f"khmer-diar-eval/{uri}"

    # Step 1: presigned upload URL
    resp = requests.post(
        f"{API_BASE}/media/input",
        json={"url": f"media://{object_key}"},
        headers=_headers(api_key),
        timeout=30,
    )
    resp.raise_for_status()
    presigned_url = resp.json()["url"]

    # Step 2: upload the raw audio bytes
    with open(audio_path, "rb") as f:
        put_resp = requests.put(presigned_url, data=f, timeout=120)
    put_resp.raise_for_status()

    # Step 3: submit the diarization job
    resp = requests.post(
        f"{API_BASE}/diarize",
        json={"url": f"media://{object_key}"},
        headers=_headers(api_key),
        timeout=30,
    )
    resp.raise_for_status()
    job_id = resp.json()["jobId"]

    # Step 4: poll for completion
    deadline = time.monotonic() + POLL_TIMEOUT_SECS
    while True:
        resp = requests.get(f"{API_BASE}/jobs/{job_id}", headers=_headers(api_key), timeout=30)
        resp.raise_for_status()
        job = resp.json()
        status = job.get("status")
        if status == "succeeded":
            return job["output"]
        if status == "failed":
            raise RuntimeError(f"Precision-2 job {job_id} for {uri} failed: {job.get('output', {}).get('error')}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"Precision-2 job {job_id} for {uri} did not finish within {POLL_TIMEOUT_SECS}s")
        time.sleep(POLL_INTERVAL_SECS)


def diarization_output_to_annotation(uri, output):
    annotation = Annotation(uri=uri)
    for turn in output.get("diarization", []):
        start, end, speaker = turn["start"], turn["end"], turn["speaker"]
        if end > start:
            annotation[Segment(float(start), float(end))] = speaker
    return annotation


def get_hypothesis_fn(api_key):
    def get_hypothesis(file):
        uri = file["uri"]
        print(f"  submitting {uri} to Precision-2 ...")
        output = upload_and_diarize(file["audio"], uri, api_key)
        return diarization_output_to_annotation(uri, output)

    return get_hypothesis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="precision2_zero_shot")
    ap.add_argument("--database-yml", default="pyannote/database.yml")
    ap.add_argument("--api-key", default=os.environ.get("PYANNOTEAI_API_KEY"))
    args = ap.parse_args()

    if not args.api_key:
        raise SystemExit("No API key provided. Pass --api-key or set $PYANNOTEAI_API_KEY.")

    protocol = load_test_protocol(args.database_yml)

    print("Running pyannoteAI Precision-2 (commercial API) zero-shot on the test split...")
    print("This costs money per audio-hour processed -- see the module docstring.")

    score_and_save(
        run_name=args.run_name,
        checkpoint_desc="pyannoteAI Precision-2 (hosted API, no fine-tuning possible)",
        protocol=protocol,
        get_hypothesis=get_hypothesis_fn(args.api_key),
        database_yml=args.database_yml,
    )


if __name__ == "__main__":
    main()
