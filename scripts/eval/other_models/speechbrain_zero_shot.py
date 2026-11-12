#!/usr/bin/env python3
"""
Zero-shot diarization baseline #2 (of the "other models" comparison, run
alongside pyannote): SpeechBrain's pretrained VAD (speechbrain/vad-crdnn-
libriparty) for speech regions + pretrained ECAPA-TDNN speaker embeddings
(speechbrain/spkrec-ecapa-voxceleb, VoxCeleb-trained) + spectral clustering
(automatic speaker count, no oracle) via scripts/eval/other_models/common.py.

No fine-tuning -- this establishes SpeechBrain's "before adaptation" number
on the real Khmer test set, exactly like scripts/eval/run_zero_shot.py does
for pyannote. Run this in Colab (GPU optional -- ECAPA + VAD are both light
enough for CPU on a 7-file/3.45h test set, just slower).

Usage:
  python3 scripts/eval/other_models/speechbrain_zero_shot.py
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

VAD_SOURCE = "speechbrain/vad-crdnn-libriparty"
EMBEDDING_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"


def build_hypothesis_fn(vad, embedder, device):
    import torchaudio

    def get_hypothesis(file):
        audio_path = file["audio"]
        uri = file["uri"]

        # 1. VAD -> speech regions (seconds)
        boundaries = vad.get_speech_segments(audio_path)
        vad_segments = [(float(b[0]), float(b[1])) for b in boundaries]
        if not vad_segments:
            return segments_to_annotation(uri, [])

        # 2. fixed-length overlapping windows within each speech region
        windows = windows_from_vad_segments(vad_segments)
        if not windows:
            return segments_to_annotation(uri, [])

        # 3. ECAPA embedding per window
        signal, sr = torchaudio.load(audio_path)
        if signal.shape[0] > 1:
            signal = signal.mean(dim=0, keepdim=True)
        if sr != 16000:
            signal = torchaudio.functional.resample(signal, sr, 16000)
            sr = 16000

        embeddings = []
        with torch.no_grad():
            for (start, end) in windows:
                start_idx, end_idx = int(start * sr), int(end * sr)
                chunk = signal[:, start_idx:end_idx].to(device)
                if chunk.shape[1] == 0:
                    embeddings.append(torch.zeros(192))
                    continue
                emb = embedder.encode_batch(chunk).squeeze().cpu()
                embeddings.append(emb)
        embeddings = torch.stack(embeddings).numpy()

        # 4. cluster + merge -> Annotation
        labels = spectral_cluster(embeddings)
        merged = merge_windows_to_segments(uri, windows, labels)
        return segments_to_annotation(uri, merged)

    return get_hypothesis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="speechbrain_zero_shot")
    ap.add_argument("--database-yml", default="pyannote/database.yml")
    args = ap.parse_args()

    device = get_device()
    print(f"Device: {device}")

    from speechbrain.inference.VAD import VAD
    from speechbrain.inference.speaker import EncoderClassifier

    print(f"Loading VAD ({VAD_SOURCE}) ...")
    vad = VAD.from_hparams(source=VAD_SOURCE, savedir="pretrained_models/vad-crdnn-libriparty")

    print(f"Loading embedding model ({EMBEDDING_SOURCE}) ...")
    embedder = EncoderClassifier.from_hparams(
        source=EMBEDDING_SOURCE,
        savedir="pretrained_models/spkrec-ecapa-voxceleb",
        run_opts={"device": str(device)},
    )

    protocol = load_test_protocol(args.database_yml)
    get_hypothesis = build_hypothesis_fn(vad, embedder, device)
    score_and_save(
        run_name=args.run_name,
        checkpoint_desc=f"{VAD_SOURCE} (VAD) + {EMBEDDING_SOURCE} (embeddings), no fine-tuning, spectral clustering",
        protocol=protocol,
        get_hypothesis=get_hypothesis,
        database_yml=args.database_yml,
    )


if __name__ == "__main__":
    main()
