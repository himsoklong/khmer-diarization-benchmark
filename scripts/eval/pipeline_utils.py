"""
Shared helpers for building a full pyannote SpeakerDiarization pipeline,
either the stock pretrained one (zero-shot baseline) or one with our
fine-tuned segmentation model swapped in (baseline/augmented experiments).

Written for pyannote.audio 4.0.7. Embedding + clustering (PLDA) always come
from pyannote/speaker-diarization-community-1 with their published tuned
hyperparameters, in every condition (zero-shot, fine-tuned-real,
fine-tuned-augmented) -- only the segmentation model changes across
conditions. This isolates the effect of fine-tuning/augmenting the
segmentation stage rather than confounding it with different
embedding/clustering settings.
"""
import tempfile
from pathlib import Path

import torch
from pyannote.audio import Model, Pipeline
from pyannote.audio.pipelines import SpeakerDiarization as SpeakerDiarizationPipeline

BASE_CHECKPOINT = "pyannote/speaker-diarization-community-1"


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_pretrained_pipeline(hf_token):
    """Zero-shot baseline: the stock pretrained pipeline, no fine-tuning."""
    pipeline = Pipeline.from_pretrained(BASE_CHECKPOINT, token=hf_token)
    if pipeline is None:
        raise RuntimeError(
            f"Could not load {BASE_CHECKPOINT}. Make sure you've accepted its "
            "gate on huggingface.co with the account that owns --hf-token."
        )
    device = _device()
    pipeline.to(device)
    print(f"Pipeline moved to {device}")
    return pipeline


def build_finetuned_pipeline(checkpoint_path, hf_token):
    """Full pipeline with our fine-tuned segmentation model swapped in.

    Reuses community-1's own tuned clustering/embedding hyperparameters
    (min_duration_off, clustering thresholds, etc.) by loading a reference
    pretrained pipeline and copying its instantiated params onto the custom
    one -- these were never re-tuned for Khmer specifically (that would need
    its own held-out validation budget), which is a documented
    simplification, not an oversight.
    """
    device = _device()
    finetuned_model = Model.from_pretrained(checkpoint_path)
    finetuned_model.to(device)

    custom = SpeakerDiarizationPipeline(
        segmentation=finetuned_model,
        embedding={"checkpoint": BASE_CHECKPOINT, "subfolder": "embedding"},
        plda={"checkpoint": BASE_CHECKPOINT, "subfolder": "plda"},
        token=hf_token,
    )
    custom.to(device)
    print(f"Pipeline moved to {device}")

    reference = build_pretrained_pipeline(hf_token)
    with tempfile.TemporaryDirectory() as tmp:
        params_path = Path(tmp) / "params.yml"
        reference.dump_params(params_path)
        custom.load_params(params_path)

    return custom
