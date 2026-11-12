#!/usr/bin/env python3
"""
Zero-shot diarization baseline #3: Wav2Vec2 (XLSR-53, multilingual
self-supervised) as the speaker-embedding backbone, in the same VAD +
windowing + spectral clustering harness as speechbrain_zero_shot.py (see
common.py) -- this isolates the effect of the embedding model itself, since
VAD and clustering are held identical across the SpeechBrain and Wav2Vec2
runs.

This follows the same motivation as Abdullah et al. 2025 (cited in
paper/sections/related_work.md, \\cite{abdullah2025wav2vec}): fine-tuned
Wav2Vec2 representations helped low-resource (Kurdish) diarization there.
We don't fine-tune here (that's out of scope for the zero-shot comparison --
if there's time after the 3 core pyannote experiments, a Wav2Vec2 fine-tune
would be the natural follow-up, mirroring configs/finetune_community1.yaml's real-only
fine-tune), we just use pretrained Wav2Vec2 as an off-the-shelf embedding
extractor, mean-pooling its last hidden state per window as the speaker
embedding.

VAD here uses silero-vad (not SpeechBrain's) to make sure this script has no
speechbrain runtime dependency (it does still import speechbrain.processing
.diarization for the shared spectral clustering code in common.py -- that's
just the clustering algorithm, not a diarization component of its own).

Usage:
  python3 scripts/eval/other_models/wav2vec2_zero_shot.py
  python3 scripts/eval/other_models/wav2vec2_zero_shot.py --model facebook/wav2vec2-large-xlsr-53
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    get_device,
    load_test_protocol,
    merge_windows_to_segments,
    score_and_save,
    segments_to_annotation,
    spectral_cluster,
    windows_from_vad_segments,
)

# XLSR-53 (multilingual, 53 languages) rather than the English-only base
# model -- Khmer isn't in its training languages either, but a multilingual
# SSL model is the more defensible zero-shot choice than an English-only one.
DEFAULT_MODEL = "facebook/wav2vec2-large-xlsr-53"


def build_hypothesis_fn(processor, model, vad_model, device):
    from silero_vad import get_speech_timestamps, read_audio

    def get_hypothesis(file):
        audio_path = file["audio"]
        uri = file["uri"]

        # 1. VAD -> speech regions (seconds)
        wav = read_audio(audio_path)  # silero-vad reads+resamples to 16kHz
        vad_ts = get_speech_timestamps(wav, vad_model, return_seconds=True)
        vad_segments = [(ts["start"], ts["end"]) for ts in vad_ts]
        if not vad_segments:
            return segments_to_annotation(uri, [])

        # 2. fixed-length overlapping windows within each speech region
        windows = windows_from_vad_segments(vad_segments)
        if not windows:
            return segments_to_annotation(uri, [])

        sr = 16000

        # 3. Wav2Vec2 embedding per window (mean-pooled last hidden state)
        embeddings = []
        with torch.no_grad():
            for (start, end) in windows:
                start_idx, end_idx = int(start * sr), int(end * sr)
                chunk = wav[start_idx:end_idx]
                if chunk.numel() == 0:
                    embeddings.append(torch.zeros(model.config.hidden_size))
                    continue
                inputs = processor(chunk.numpy(), sampling_rate=sr, return_tensors="pt")
                input_values = inputs.input_values.to(device)
                hidden = model(input_values).last_hidden_state  # [1, T, H]
                embeddings.append(hidden.mean(dim=1).squeeze().cpu())
        embeddings = torch.stack(embeddings).numpy()

        # 4. cluster + merge -> Annotation
        labels = spectral_cluster(embeddings)
        merged = merge_windows_to_segments(uri, windows, labels)
        return segments_to_annotation(uri, merged)

    return get_hypothesis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="wav2vec2_zero_shot")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--database-yml", default="pyannote/database.yml")
    args = ap.parse_args()

    device = get_device()
    print(f"Device: {device}")

    from silero_vad import load_silero_vad
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

    print("Loading silero-vad ...")
    vad_model = load_silero_vad()

    print(f"Loading Wav2Vec2 ({args.model}) ...")
    processor = Wav2Vec2FeatureExtractor.from_pretrained(args.model)
    model = Wav2Vec2Model.from_pretrained(args.model).to(device)
    model.eval()

    protocol = load_test_protocol(args.database_yml)
    get_hypothesis = build_hypothesis_fn(processor, model, vad_model, device)
    score_and_save(
        run_name=args.run_name,
        checkpoint_desc=f"{args.model} (embeddings, no fine-tuning) + silero-vad + spectral clustering",
        protocol=protocol,
        get_hypothesis=get_hypothesis,
        database_yml=args.database_yml,
    )


if __name__ == "__main__":
    main()
