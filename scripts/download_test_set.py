#!/usr/bin/env python3
"""
Download the gated test-set audio from the Hugging Face Hub into data/audio/ and check it.

Before running:
  1. Request access at https://huggingface.co/datasets/longhim99/khmer-diarization-benchmark
     and wait for approval.
  2. pip install -U huggingface_hub
  3. export HF_TOKEN=hf_...   (a token from the approved account)

Usage:
  python scripts/download_test_set.py
"""
import argparse, hashlib, os, shutil, sys
from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

ap = argparse.ArgumentParser()
ap.add_argument("--repo-id", default="longhim99/khmer-diarization-benchmark")
ap.add_argument("--revision", default=None, help="tag or commit (default: latest)")
ap.add_argument("--cache-dir", default=os.path.join(ROOT, ".hf_download"))
args = ap.parse_args()

try:
    snap = snapshot_download(args.repo_id, repo_type="dataset", revision=args.revision,
                             local_dir=args.cache_dir, token=os.environ.get("HF_TOKEN"))
except Exception as e:  # gated / not approved / bad token
    sys.exit(f"Download failed: {e}\nHave you requested access, been approved, and set HF_TOKEN?")

bad = 0
for line in open(os.path.join(snap, "checksums.sha256")):
    digest, rel = line.split(maxsplit=1)
    rel = rel.strip()
    if sha256(os.path.join(snap, rel)) != digest:
        print("CHECKSUM MISMATCH:", rel); bad += 1
    # the references on the Hub must match the ones in this repo
    if rel.startswith(("rttm/", "uem/")):
        local = os.path.join(ROOT, "data", rel)
        if not os.path.isfile(local) or sha256(local) != digest:
            print("ANNOTATION DIFFERS FROM REPO COPY:", rel); bad += 1
if bad:
    sys.exit(f"{bad} problem(s) found -- not copying audio.")

out = os.path.join(ROOT, "data", "audio")
os.makedirs(out, exist_ok=True)
n = 0
for name in sorted(os.listdir(os.path.join(snap, "audio"))):
    if name.endswith(".wav"):
        shutil.copy2(os.path.join(snap, "audio", name), os.path.join(out, name)); n += 1
print(f"OK: {n} test files verified and copied to {out}")
