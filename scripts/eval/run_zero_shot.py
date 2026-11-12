#!/usr/bin/env python3
"""
Experiment #1: zero-shot baseline. Runs the stock, pretrained
pyannote/speaker-diarization-community-1 pipeline as-is (no fine-tuning) on
the real Khmer test set.

Scoring goes through scripts/eval/other_models/common.py's score_and_save
(added 2026-09-08) -- the same path the six "other model" experiments use,
so this run's metrics.json has the same schema as every other experiment:
overall_der, overall_jer (Jaccard Error Rate), overall_components (missed
detection / false alarm / confusion breakdown), and the per-file versions
of each. Previously this script only wrote overall_der/per_file_der, which
meant the paper's central zero-shot-vs-fine-tuned comparison (Section 5.2)
was the one place that breakdown wasn't available -- fixed by routing
through the shared helper instead of duplicating a thinner version of it.

Usage:
  python3 scripts/eval/run_zero_shot.py --hf-token <token>
"""
import argparse
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)
sys.path.insert(0, os.path.join(_THIS_DIR, "other_models"))
from pipeline_utils import build_pretrained_pipeline  # noqa: E402
from common import load_test_protocol, score_and_save, REAL_TEST_PROTOCOL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="zero_shot")
    ap.add_argument("--database-yml", default="pyannote/database.yml")
    ap.add_argument("--protocol", default=REAL_TEST_PROTOCOL)
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    args = ap.parse_args()

    if not args.hf_token:
        raise SystemExit("No HF token provided. Pass --hf-token or set $HF_TOKEN.")

    protocol = load_test_protocol(args.database_yml, args.protocol)

    print("Loading stock pretrained pyannote/speaker-diarization-community-1 ...")
    pipeline = build_pretrained_pipeline(args.hf_token)

    def get_hypothesis(file):
        # pyannote.audio 4.x: pipeline(file) returns a DiarizeOutput dataclass,
        # not a plain Annotation -- the Annotation pyannote.metrics needs is
        # at .speaker_diarization.
        return pipeline(file).speaker_diarization

    score_and_save(
        run_name=args.run_name,
        checkpoint_desc="pyannote/speaker-diarization-community-1 (no fine-tuning)",
        protocol=protocol,
        get_hypothesis=get_hypothesis,
    )


if __name__ == "__main__":
    main()
