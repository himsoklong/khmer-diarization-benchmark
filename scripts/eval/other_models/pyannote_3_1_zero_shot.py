#!/usr/bin/env python3
"""
Extra baseline: zero-shot pyannote/speaker-diarization-3.1 -- the last
fully open-source pyannote pipeline, predating pyannoteAI's
community-1/precision-2 split. Complements the community-1
zero-shot baseline (scripts/eval/run_zero_shot.py) and the commercial
Precision-2 API baseline (precision2_zero_shot.py).

IMPORTANT -- separate environment from the rest of this repo:
pyannote/speaker-diarization-3.1 is built for pyannote.audio ~3.1.x. The
rest of this repo (run_zero_shot.py, finetune_segmentation.py,
pipeline_utils.py) is pinned to pyannote.audio==4.0.7 for
community-1 -- the pipeline internals changed enough between 3.x and 4.x
(e.g. 4.x wraps pipeline output in a DiarizeOutput dataclass; segmentation
config schema differs) that both versions are NOT safely installable in the
same environment. Run this script in its own Colab notebook
(scripts/run_pyannote31.ipynb) with pyannote.audio pinned to 3.1.1, exactly
like the four other-model scripts each get their own notebook -- see the
project's "N models running concurrently means N self-contained notebooks"
lesson in project memory.

Gated model: like community-1, you need to accept the pyannote/
speaker-diarization-3.1 gate (and its two dependency gates,
pyannote/segmentation-3.0 and pyannote/embedding wav2vec2 base -- check the
model card on Hugging Face for exact dependency gates) on huggingface.co
with the account whose token you pass here.

Usage:
  python3 scripts/eval/other_models/pyannote_3_1_zero_shot.py --hf-token <token>
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get_device, load_test_protocol, score_and_save  # noqa: E402

CHECKPOINT = "pyannote/speaker-diarization-3.1"


def build_pipeline(hf_token):
    # Compatibility shim: pyannote.audio 3.1.1's core/io.py calls the legacy
    # torchaudio.set_audio_backend() at import time. Recent torchaudio builds
    # (as shipped by current Colab GPU runtimes) removed that deprecated
    # backend-dispatch API entirely, so the bare `from pyannote.audio import
    # Pipeline` below raises AttributeError before any of our code runs.
    # Backend selection is automatic in modern torchaudio (soundfile support
    # is on by default when the package is installed), so these can safely
    # be no-ops -- added 2026-09-09 after this broke on a fresh Colab runtime.
    import torchaudio
    if not hasattr(torchaudio, "set_audio_backend"):
        torchaudio.set_audio_backend = lambda backend=None: None
    if not hasattr(torchaudio, "get_audio_backend"):
        torchaudio.get_audio_backend = lambda: "soundfile"
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]

    # Second compatibility shim, same root cause: pyannote.audio 3.1.1
    # predates NumPy 2.0, which removed a batch of deprecated top-level
    # aliases (np.NaN et al.) that 3.1.1's own source still references
    # (e.g. core/inference.py's `missing: float = np.NaN` default arg,
    # evaluated at class-definition time on import). Restore the aliases
    # that are simple 1:1 renames -- identical values, so this changes no
    # behavior -- rather than chase each one as it crashes on a fresh run.
    import numpy as np
    _np_2_0_removed_aliases = {
        "NaN": np.nan, "NAN": np.nan, "Inf": np.inf, "Infinity": np.inf,
        "PINF": np.inf, "NINF": -np.inf, "PZERO": 0.0, "NZERO": -0.0,
        "float_": np.float64, "int_": np.int_ if hasattr(np, "int_") else np.int64,
        "complex_": np.complex128, "bool8": np.bool_,
        "unicode_": np.str_, "string_": np.bytes_,
    }
    for _name, _value in _np_2_0_removed_aliases.items():
        if not hasattr(np, _name):
            setattr(np, _name, _value)

    # Third compatibility shim, same root cause again: pyannote.audio 3.1.1's
    # own Pipeline.from_pretrained() (core/pipeline.py) calls
    # huggingface_hub.hf_hub_download(..., use_auth_token=...) internally.
    # huggingface_hub renamed that kwarg to `token` and removed the old name
    # in the version Colab installs by default, so this breaks regardless of
    # what keyword we pass to from_pretrained() ourselves. Patch the
    # huggingface_hub functions before pyannote.audio imports them (this is
    # the first import of pyannote.audio in this process, so every submodule
    # that does `from huggingface_hub import hf_hub_download` picks up the
    # patched version) -- translates the deprecated kwarg through, same
    # value, new name, no behavior change.
    import huggingface_hub

    def _compat_wrap(fn):
        def wrapped(*args, **kwargs):
            if "use_auth_token" in kwargs:
                kwargs.setdefault("token", kwargs.pop("use_auth_token"))
            return fn(*args, **kwargs)
        return wrapped

    huggingface_hub.hf_hub_download = _compat_wrap(huggingface_hub.hf_hub_download)
    huggingface_hub.snapshot_download = _compat_wrap(huggingface_hub.snapshot_download)

    # Fourth compatibility shim, same root cause again: pyannote.audio 3.1.1's
    # tasks/segmentation/mixins.py (pulled in transitively just by importing
    # Pipeline -- pipelines/voice_activity_detection.py -> tasks/__init__.py
    # -> segmentation.multilabel -> segmentation.mixins -- even though we
    # only need inference, not training) does
    # `from torchaudio.backend.common import AudioMetaData`. Recent torchaudio
    # dropped the whole torchaudio.backend subpackage as part of its I/O
    # rewrite and moved AudioMetaData to the top-level torchaudio namespace.
    # Register a synthetic torchaudio.backend.common module exposing it so
    # the old import path still resolves -- this is a real missing module,
    # not just a missing attribute, so it needs a sys.modules entry rather
    # than a plain setattr like the earlier shims.
    import sys
    import types

    if "torchaudio.backend" not in sys.modules:
        _backend_common = types.ModuleType("torchaudio.backend.common")
        _AudioMetaData = getattr(torchaudio, "AudioMetaData", None)
        if _AudioMetaData is None:
            # Fallback if even the top-level alias is gone: minimal stand-in
            # with the same fields the old class exposed.
            from dataclasses import dataclass

            @dataclass
            class _AudioMetaData:  # noqa: N801
                sample_rate: int
                num_frames: int
                num_channels: int
                bits_per_sample: int
                encoding: str

        _backend_common.AudioMetaData = _AudioMetaData
        _backend_pkg = types.ModuleType("torchaudio.backend")
        _backend_pkg.common = _backend_common
        sys.modules["torchaudio.backend"] = _backend_pkg
        sys.modules["torchaudio.backend.common"] = _backend_common
        torchaudio.backend = _backend_pkg

    # Fifth compatibility shim, same root cause family: PyTorch 2.6 flipped
    # torch.load()'s default from weights_only=False to weights_only=True
    # for security (only allowlisted globals can unpickle). pyannote.audio
    # 3.1.1's checkpoint loading (Model.from_pretrained -> PyTorch
    # Lightning's pl_load -> torch.load, none of which pass weights_only
    # explicitly) predates this and trips over classes pickled into the
    # checkpoint (e.g. torch.torch_version.TorchVersion) that aren't on the
    # default safe-globals allowlist. The checkpoint is the official gated
    # pyannote/segmentation-3.0 model fetched from Hugging Face with our own
    # token, i.e. a trusted source, so restore the pre-2.6 default rather
    # than allowlist individual globals one crash at a time -- there may be
    # more than just TorchVersion in there.
    import torch

    _orig_torch_load = torch.load

    def _torch_load_compat(*args, **kwargs):
        # NOTE: must force-override, not kwargs.setdefault(...). The actual
        # call site that crashes (lightning_fabric.utilities.cloud_io._load,
        # called via pyannote.audio's Model.from_pretrained -> pl_load) does
        # NOT omit weights_only -- for a local checkpoint path it always
        # passes weights_only=None explicitly (its own default), and
        # torch.load(..., weights_only=None) behaves the same as
        # weights_only=True (still fails). setdefault() only fires when the
        # key is absent, so it would have silently done nothing here --
        # caught by testing this against lightning_fabric's real call
        # pattern before running it on Colab again.
        if kwargs.get("weights_only") is not False:
            kwargs["weights_only"] = False
        return _orig_torch_load(*args, **kwargs)

    torch.load = _torch_load_compat

    # Sixth compatibility shim, same root cause family again: pyannote.audio
    # 3.1.1's core/io.py calls torchaudio.info(file) to read a file's sample
    # rate/frame count before cropping (Audio.crop -> get_torchaudio_info).
    # Current torchaudio builds have dropped torchaudio.info() entirely as
    # part of moving audio I/O to a separate torchcodec backend -- confirmed
    # against an isolated venv mirroring Colab's current torchaudio version
    # (only load()/save() remain at the top level). Reimplement info() on
    # top of soundfile instead, which reads metadata straight from the file
    # header -- tested against a real wav file before deploying this.
    if not hasattr(torchaudio, "info"):
        from dataclasses import dataclass as _dataclass6

        _AudioMetaDataInfo = getattr(torchaudio, "AudioMetaData", None)
        if _AudioMetaDataInfo is None:
            @_dataclass6
            class _AudioMetaDataInfo:  # noqa: N801
                sample_rate: int
                num_frames: int
                num_channels: int
                bits_per_sample: int
                encoding: str

        def _torchaudio_info_compat(filepath, *args, **kwargs):
            import soundfile as sf

            sfi = sf.info(str(filepath))
            return _AudioMetaDataInfo(
                sample_rate=sfi.samplerate,
                num_frames=sfi.frames,
                num_channels=sfi.channels,
                bits_per_sample=0,  # not exposed by soundfile; unused by pyannote's crop path
                encoding=sfi.subtype or "",
            )

        torchaudio.info = _torchaudio_info_compat

    # Seventh compatibility shim, directly downstream of the sixth: even
    # where torchaudio.load() still exists as a name, current torchaudio
    # builds route it internally through load_with_torchcodec(), which
    # raises ImportError unless the separate `torchcodec` package happens
    # to be installed -- confirmed empirically in the same isolated venv
    # (pyannote.audio~=3.1.1's own pip line does not pull torchcodec in).
    # core/io.py's Audio.__call__ and Audio.crop both call torchaudio.load()
    # directly to read waveform samples -- this would be the very next
    # crash after the sixth shim above, so replace it unconditionally
    # (regardless of whether torchcodec happens to be present) with a
    # soundfile-based implementation returning the same
    # (waveform: Tensor[channels, samples], sample_rate: int) shape
    # torchaudio.load() has always returned, handling the frame_offset/
    # num_frames kwargs pyannote's crop path actually passes.
    def _torchaudio_load_compat(filepath, *args, **kwargs):
        import soundfile as sf

        frame_offset = kwargs.get("frame_offset", 0)
        num_frames = kwargs.get("num_frames", -1)
        data, sr = sf.read(
            str(filepath),
            start=frame_offset,
            frames=num_frames if (num_frames is not None and num_frames > 0) else -1,
            dtype="float32",
            always_2d=True,
        )
        # soundfile returns (samples, channels); torchaudio.load returns
        # (channels, samples).
        waveform = torch.from_numpy(np.ascontiguousarray(data.T))
        if num_frames and num_frames > 0 and waveform.shape[1] < num_frames:
            # Requested chunk ran past EOF (can happen on a file's last
            # frame due to rounding) -- zero-pad to the exact requested
            # length, matching what pyannote's own mode="pad" callers
            # already expect: a fixed frame count back from this call.
            pad = num_frames - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, pad))
        return waveform, sr

    torchaudio.load = _torchaudio_load_compat

    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(CHECKPOINT, use_auth_token=hf_token)
    if pipeline is None:
        raise RuntimeError(
            f"Could not load {CHECKPOINT}. Make sure you've accepted its gate "
            "(and any dependency-model gates it lists on its Hugging Face model "
            "card) with the account that owns --hf-token."
        )
    device = get_device()
    pipeline.to(device)
    print(f"Pipeline moved to {device}")
    return pipeline


def get_hypothesis_fn(pipeline):
    def get_hypothesis(file):
        output = pipeline(file["audio"])
        # pyannote.audio 3.x's SpeakerDiarization pipeline returns a plain
        # pyannote.core.Annotation directly. If this is ever run under a
        # pyannote.audio 4.x env by mistake, the call would instead return a
        # DiarizeOutput dataclass (see run_zero_shot.py) -- handle both so a
        # version mismatch fails loudly in the DER numbers rather than
        # silently via an AttributeError deep in scoring.
        if hasattr(output, "speaker_diarization"):
            return output.speaker_diarization
        return output

    return get_hypothesis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="pyannote_3_1_zero_shot")
    ap.add_argument("--database-yml", default="pyannote/database.yml")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    args = ap.parse_args()

    if not args.hf_token:
        raise SystemExit("No HF token provided. Pass --hf-token or set $HF_TOKEN.")

    protocol = load_test_protocol(args.database_yml)

    print(f"Loading stock pretrained {CHECKPOINT} ...")
    pipeline = build_pipeline(args.hf_token)

    score_and_save(
        run_name=args.run_name,
        checkpoint_desc=f"{CHECKPOINT} (no fine-tuning)",
        protocol=protocol,
        get_hypothesis=get_hypothesis_fn(pipeline),
        database_yml=args.database_yml,
    )


if __name__ == "__main__":
    main()
