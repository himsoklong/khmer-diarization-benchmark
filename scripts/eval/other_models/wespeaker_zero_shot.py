#!/usr/bin/env python3
"""
Zero-shot diarization baseline #4: WeSpeaker's own end-to-end diarization
pipeline (its own silero-vad VAD + its own pretrained ResNet221 embedding
model, VoxCeleb-trained, + its own UMAP/spectral clustering), used exactly
as the toolkit ships it via Speaker.diarize(). Unlike speechbrain_zero_shot
.py / wav2vec2_zero_shot.py, this does NOT go through common.py's shared
VAD+clustering harness -- WeSpeaker is being evaluated as a complete system,
which is the fairer zero-shot comparison for a toolkit that's designed to be
used end-to-end.

No fine-tuning -- establishes WeSpeaker's "before adaptation" number on the
real Khmer test set.

Requires `pip install -e .` from a cloned wenet-e2e/wespeaker checkout (no
PyPI package exists for it as of 2026-08) -- see
scripts/eval/other_models/README.md for the exact setup steps, including a
required local patch to wespeaker/frontend/__init__.py (its s3prl optional
frontend import crashes on current torchaudio; we only use the default
'fbank' frontend for the ResNet221 model, so it's patched to fail soft
instead of crashing package import).

Usage:
  python3 scripts/eval/other_models/wespeaker_zero_shot.py
  python3 scripts/eval/other_models/wespeaker_zero_shot.py --model english
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get_device, load_test_protocol, score_and_save, segments_to_annotation  # noqa: E402

# "english" = voxceleb_resnet221_LM -- VoxCeleb (English-speaker-dominant)
# trained, same "Western-trained model applied zero-shot to Khmer" framing
# as the other three models in this comparison. See wespeaker/cli/hub.py
# Hub.Assets for the other available pretrained options (chinese, campplus,
# vblinkp/vblinkf, w2vbert2_mfa).
DEFAULT_MODEL = "english"


def build_hypothesis_fn(speaker_model):
    def get_hypothesis(file):
        audio_path = file["audio"]
        uri = file["uri"]
        merged_segments = speaker_model.diarize(audio_path, utt=uri)
        return segments_to_annotation(uri, merged_segments)

    return get_hypothesis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="wespeaker_zero_shot")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="wespeaker pretrained model name (see wespeaker/cli/hub.py Hub.Assets) or a local model dir")
    ap.add_argument("--database-yml", default="pyannote/database.yml")
    args = ap.parse_args()

    import wespeaker

    device = get_device()
    print(f"Device: {device}")

    print(f"Loading WeSpeaker pretrained model ({args.model}) ...")
    speaker_model = wespeaker.load_model(args.model)
    speaker_model.set_resample_rate(16000)
    # wespeaker.Speaker.__init__() hardcodes self.device = torch.device('cpu')
    # and never moves the model to GPU on its own -- set_device() must be
    # called explicitly, same lesson already hit with pyannote's own models
    # (see scripts/eval/other_models/README.md / project notes). Without
    # this, embedding extraction runs on CPU even inside a Colab GPU
    # runtime -- much slower (WeSpeaker's own tqdm progress bar over
    # per-file subsegment batches is the visible symptom: ~28s/it on CPU
    # for what should be a sub-second GPU batch).
    speaker_model.set_device(str(device))

    protocol = load_test_protocol(args.database_yml)
    get_hypothesis = build_hypothesis_fn(speaker_model)
    score_and_save(
        run_name=args.run_name,
        checkpoint_desc=f"wespeaker/{args.model} (own VAD+embedding+clustering pipeline, no fine-tuning)",
        protocol=protocol,
        get_hypothesis=get_hypothesis,
        database_yml=args.database_yml,
    )


if __name__ == "__main__":
    main()
