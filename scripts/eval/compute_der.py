#!/usr/bin/env python3
"""
Evaluate a fine-tuned pipeline against the real test set: DER, JER
(Jaccard Error Rate), and the missed-detection/false-alarm/confusion
component breakdown.

Always evaluates against KhmerPodcast.SpeakerDiarization.Benchmark's test
split -- test is always real audio regardless of what the model was
trained on, so results are directly comparable across experiments.

Rewritten for pyannote.audio 4.0.7: the previous version tried
`Pipeline.from_pretrained(checkpoint)` directly on a *segmentation-only*
checkpoint, which doesn't work -- a fine-tuned segmentation model isn't a
full diarization pipeline (segmentation + embedding + clustering). This
plugs the fine-tuned segmentation model into a full SpeakerDiarization
pipeline via scripts/eval/pipeline_utils.py, reusing community-1's tuned
embedding/clustering hyperparameters.

Scoring goes through scripts/eval/other_models/common.py's score_and_save
(added 2026-09-08) -- the same path the six "other model" experiments use,
so this run's metrics.json has the same schema as every other experiment
(overall_der, overall_jer, overall_components, and per-file versions of
each). Previously this script only wrote overall_der/per_file_der, which
meant the paper's central zero-shot-vs-fine-tuned comparison (Section 5.2)
was the one place that breakdown wasn't available.

For the zero-shot (no fine-tuning) baseline, use run_zero_shot.py instead.

Usage:
  python3 scripts/eval/compute_der.py --checkpoint experiments/community1_finetuned/best.ckpt --run-name community1_finetuned --hf-token <token>
"""
import argparse
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)
sys.path.insert(0, os.path.join(_THIS_DIR, "other_models"))
from pipeline_utils import build_finetuned_pipeline  # noqa: E402
from common import load_test_protocol, score_and_save, REAL_TEST_PROTOCOL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--database-yml", default="pyannote/database.yml")
    ap.add_argument("--protocol", default=REAL_TEST_PROTOCOL)
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    args = ap.parse_args()

    if not args.hf_token:
        raise SystemExit("No HF token provided. Pass --hf-token or set $HF_TOKEN.")

    protocol = load_test_protocol(args.database_yml, args.protocol)

    print(f"Building pipeline from fine-tuned checkpoint: {args.checkpoint}")
    pipeline = build_finetuned_pipeline(args.checkpoint, args.hf_token)

    def get_hypothesis(file):
        # pyannote.audio 4.x: pipeline(file) returns a DiarizeOutput dataclass,
        # not a plain Annotation -- the Annotation pyannote.metrics needs is
        # at .speaker_diarization.
        return pipeline(file).speaker_diarization

    score_and_save(
        run_name=args.run_name,
        checkpoint_desc=args.checkpoint,
        protocol=protocol,
        get_hypothesis=get_hypothesis,
    )


if __name__ == "__main__":
    main()
