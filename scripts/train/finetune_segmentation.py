#!/usr/bin/env python3
"""
Fine-tune the pyannote speaker-diarization-community-1 segmentation model on
the Khmer diarization data (real-only, or real+synthetic).

Written for pyannote.audio 4.0.7 (pinned in environment/requirements.txt).
The old version of this script targeted pyannote.audio 3.x's `Segmentation`
task, which no longer exists in 4.x -- the fine-tuning task class is now
called `SpeakerDiarization` (it's the same powerset segmentation model,
just renamed as part of the 4.0 refactor). See:
  https://github.com/pyannote/pyannote-audio/releases (v4.0.0 notes)

Base checkpoint: pyannote/speaker-diarization-community-1, "segmentation"
subfolder. This is the current (as of Aug 2026) actively-maintained gated
model on HF -- it supersedes the old standalone pyannote/segmentation-3.0
repo and is what `Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")`
uses by default for its segmentation stage, so fine-tuning it (rather than
the older standalone checkpoint) keeps the zero-shot / baseline / augmented
comparison on a consistent architecture family. Per pyannoteAI's own
announcement, community-1's segmentation stage has "the same segmentation
performance as pyannote.audio 3.1" -- i.e. it IS segmentation-3.0-equivalent,
just distributed differently.

You need:
  - An HF account with access to pyannote/speaker-diarization-community-1
    (visit the model page, accept the gate) and a read token
    (huggingface.co/settings/tokens), passed via --hf-token or the
    HF_TOKEN environment variable.
  - GPU (Colab). This will run on CPU but will be extremely slow.

The real+synthetic merge (previously a TODO/known bug -- train_files was
built but never actually passed to the task) is implemented via
CombinedProtocol below: a proper pyannote.database SpeakerDiarizationProtocol
subclass whose train() chains the real and synthetic protocols' train()
generators (each file resolves its own audio path independently, so this
works fine even though real/synthetic audio live under different
Databases/path templates in database.yml), and whose development()/test()
stay real-only -- validation and (later) evaluation are always against real
Khmer speech. This exact approach was smoke-tested against the installed
pyannote.audio/pyannote.database versions with dummy fixtures before being
put here.

Usage:
  python3 scripts/train/finetune_segmentation.py --config configs/finetune_community1.yaml
"""
import argparse
import os
import shutil
import subprocess
import types
import warnings

import torch
import yaml
# pyannote.audio's Model subclasses lightning.pytorch.LightningModule (the
# `lightning` package), not the separate `pytorch_lightning` package -- even
# at identical version numbers these are different classes in this install,
# so `pl.Trainer` from the wrong one rejects the model with:
#   TypeError: `model` must be a `LightningModule` ..., got `PyanNet`
# Importing from lightning.pytorch instead matches what pyannote itself uses.
import lightning.pytorch as pl
from pyannote.audio import Model
from pyannote.audio.tasks import SpeakerDiarization
from pyannote.database import FileFinder, registry
from pyannote.database.protocol.speaker_diarization import SpeakerDiarizationProtocol

# PyTorch 2.6 changed torch.load's default from weights_only=False to True,
# which blocks unpickling any non-tensor object embedded in a checkpoint --
# including pyannote's own Specifications dataclass (and the Problem/
# Resolution enums it references), which Lightning saves as part of every
# checkpoint's hyperparameters. This breaks resuming from YOUR OWN
# checkpoint (created by this exact script) with something like:
#   "Unsupported global: GLOBAL pyannote.audio.core.task.Specifications
#    was not an allowed global by default"
# Since these are locally-trained, trusted checkpoints (not downloaded from
# an untrusted source), explicitly allowlisting them is the officially
# recommended fix -- see the "weights_only" section of
# https://pytorch.org/docs/stable/generated/torch.load.html
try:
    from pyannote.audio.core.task import Problem, Resolution, Specifications
    torch.serialization.add_safe_globals([Specifications, Problem, Resolution])
except ImportError:
    pass  # older pyannote.audio versions predate this torch 2.6 strictness

BASE_CHECKPOINT = "pyannote/speaker-diarization-community-1"
BASE_CHECKPOINT_SUBFOLDER = "segmentation"

REAL_PROTOCOL = "KhmerPodcast.SpeakerDiarization.Benchmark"
SYNTH_PROTOCOL = "SynthData.SpeakerDiarization.SyntheticProtocol"


class CombinedProtocol(SpeakerDiarizationProtocol):
    """Merges train() across the real + synthetic protocols. development()
    and test() are always real-only -- synthetic data is train-split only,
    by design (see dataset/synthetic's README / the paper's 3.2 section)."""

    def __init__(self, name, primary, extra_train_protocols=(), **kwargs):
        super().__init__(**kwargs)
        self.name = name
        self._primary = primary
        self._extra = list(extra_train_protocols)

    def train_iter(self):
        for f in self._primary.train():
            yield f
        for p in self._extra:
            for f in p.train():
                yield f

    def development_iter(self):
        yield from self._primary.development()

    def test_iter(self):
        yield from self._primary.test()


class EpochProgress(pl.callbacks.Callback):
    """Prints one compact summary line per epoch instead of relying on the
    live progress bar.

    Colab's `!python3 script.py` output capture isn't a real tty, so it
    can't redraw a progress-bar line in place -- Lightning's default Rich
    bar ends up reprinting the whole block on every refresh tick instead,
    which over a 50-epoch run can blow past Colab's output-cell line cap
    (~5000 lines) and error out. This callback replaces that with bounded,
    one-line-per-epoch logging. Paired with `enable_progress_bar=False` in
    main() below, which turns the live bar off entirely.
    """

    KEYS = ["loss/train", "loss/val", "DiarizationErrorRate"]

    def on_train_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        parts = []
        for key in self.KEYS:
            if key in metrics:
                try:
                    parts.append(f"{key}={float(metrics[key]):.4f}")
                except (TypeError, ValueError):
                    pass
        summary = " ".join(parts) if parts else "(no metrics logged yet)"
        print(
            f"[epoch {trainer.current_epoch + 1}/{trainer.max_epochs}] {summary}",
            flush=True,
        )


class DriveBackupCallback(pl.callbacks.Callback):
    """Rsyncs the local checkpoint dir (last.ckpt, best.ckpt, lightning_logs)
    to a Drive-backed directory every N epochs, so a mid-training Colab
    disconnect doesn't lose more than N epochs of progress. Without this,
    auto-resume above is useless against a real disconnect: the *local*
    last.ckpt dies with the Colab runtime, so there's nothing left to
    resume from -- only a Drive copy survives a fresh runtime. Paired with
    the Drive-restore step in main() below, which pulls a Drive checkpoint
    back down at startup if the local one is missing.

    rsync -a --update only transfers what's changed since the last sync, so
    this is cheap (typically tens of MB) even run every single epoch.
    """

    def __init__(self, local_dir, drive_dir, every_n_epochs=1):
        self.local_dir = local_dir
        self.drive_dir = drive_dir
        self.every_n_epochs = max(1, every_n_epochs)

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        if epoch % self.every_n_epochs != 0:
            return
        os.makedirs(self.drive_dir, exist_ok=True)
        result = subprocess.run(
            ["rsync", "-a", "--update", f"{self.local_dir}/", f"{self.drive_dir}/"],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"[epoch {epoch}] WARNING: Drive backup failed (training continues): "
                  f"{result.stderr.strip()[:300]}", flush=True)
        else:
            print(f"[epoch {epoch}] checkpoint backed up to Drive.", flush=True)


def build_protocol(cfg):
    real = registry.get_protocol(REAL_PROTOCOL, preprocessors={"audio": FileFinder()})

    if not cfg.get("use_synthetic", False):
        return real

    synth = registry.get_protocol(SYNTH_PROTOCOL, preprocessors={"audio": FileFinder()})
    return CombinedProtocol(
        "Combined.SpeakerDiarization.AugmentedProtocol", real, [synth]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--database-yml", default="pyannote/database.yml")
    ap.add_argument("--output-dir", default=None, help="defaults to experiments/<config-name>/")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"),
                     help="HF token with access to the gated community-1 model. "
                          "Defaults to $HF_TOKEN.")
    ap.add_argument("--drive-backup-dir", default=None,
                     help="If set (e.g. /path/to/backup_dir), "
                          "checkpoints are rsynced to <this>/<run_name>/ every "
                          "--drive-backup-every-n-epochs epochs, AND restored from there at "
                          "startup if no local checkpoint exists yet -- this is what lets a "
                          "fresh Colab runtime resume mid-training after a disconnect instead "
                          "of restarting from epoch 0.")
    ap.add_argument("--drive-backup-every-n-epochs", type=int, default=1,
                     help="How often to sync checkpoints to --drive-backup-dir. Default 1 (every "
                          "epoch) -- rsync --update only sends what changed, so this is cheap. "
                          "Raise it if Drive I/O ever becomes a bottleneck.")
    args = ap.parse_args()

    # Colab's output cell can't redraw progress-bar lines in place (it isn't
    # a real tty), so this torch_audiomentations warning -- like the Rich
    # progress bar itself -- ends up reprinted on every refresh tick across
    # worker processes, which can blow past Colab's ~5000-line output cap
    # over a long run. It's harmless (just an inferred sample-rate notice),
    # so silence the repeat.
    warnings.filterwarnings(
        "ignore",
        message="target_rate is required by Identity.*",
        category=UserWarning,
    )
    # pyannote.database's ProtocolFile warns every time a preprocessed key
    # (e.g. the "audio" path resolved by FileFinder) is looked up a second
    # time on the same file -- harmless, but this script does exactly that
    # by design: it iterates protocol.train() once here just to print the
    # training-file count, then SpeakerDiarization iterates it again
    # internally when building the task. With 1700+ synthetic files that's
    # 1700+ near-identical "existing precomputed value" lines -- the same
    # Colab output-cap risk the progress-bar fix above already addressed
    # once, so silence this one the same way rather than removing the
    # useful file-count log line.
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module=r"pyannote\.database\.protocol\.protocol",
    )

    if not args.hf_token:
        raise SystemExit(
            "No HF token provided. Pass --hf-token or set $HF_TOKEN. "
            f"You also need to have accepted {BASE_CHECKPOINT}'s gate on huggingface.co "
            "with the account that owns this token."
        )

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    run_name = cfg.get("run_name", os.path.splitext(os.path.basename(args.config))[0])
    output_dir = args.output_dir or os.path.join("experiments", run_name)
    os.makedirs(output_dir, exist_ok=True)

    drive_run_dir = None
    if args.drive_backup_dir:
        drive_run_dir = os.path.join(args.drive_backup_dir, run_name)
        local_last = os.path.join(output_dir, "last.ckpt")
        drive_last = os.path.join(drive_run_dir, "last.ckpt")
        # A fresh Colab runtime after a disconnect has NO local checkpoint --
        # the local disk that had it is gone along with the old runtime. If
        # Drive has one (from the periodic backup below, in a previous
        # session), pull it down now so the resume check just below finds it
        # and continues from there instead of epoch 0.
        if not os.path.isfile(local_last) and os.path.isfile(drive_last):
            print(f"No local checkpoint, but found one on Drive at {drive_last} -- "
                  f"restoring it before resuming (this is what saves you from re-running "
                  f"a whole training from scratch after a disconnect).")
            shutil.copy2(drive_last, local_last)
            drive_best = os.path.join(drive_run_dir, "best.ckpt")
            if os.path.isfile(drive_best):
                shutil.copy2(drive_best, os.path.join(output_dir, "best.ckpt"))

    # Auto-resume: if a previous run of this config left a last.ckpt behind
    # (e.g. a Colab disconnect mid-training and it was just restored from
    # Drive above, or you're re-running within the same session), pick up
    # training from there instead of starting over from epoch 0. If training
    # had already finished (max_epochs reached), Lightning just recognizes
    # that and exits immediately -- harmless to leave this on for a
    # completed run.
    last_ckpt_path = os.path.join(output_dir, "last.ckpt")
    resume_from = last_ckpt_path if os.path.isfile(last_ckpt_path) else None
    if resume_from:
        print(f"Found existing checkpoint at {resume_from} -- resuming from there. "
              f"Delete this file first if you want a fresh run instead.")

    registry.load_database(args.database_yml)
    protocol = build_protocol(cfg)

    n_train = sum(1 for _ in protocol.train())
    print(f"[{run_name}] {n_train} training files "
          f"(synthetic {'included' if cfg.get('use_synthetic') else 'excluded'})")

    print(f"Loading base checkpoint {BASE_CHECKPOINT} (subfolder={BASE_CHECKPOINT_SUBFOLDER}) ...")
    model = Model.from_pretrained(
        BASE_CHECKPOINT, subfolder=BASE_CHECKPOINT_SUBFOLDER, token=args.hf_token
    )

    # Match the fine-tuning chunk duration to whatever the base checkpoint was
    # itself trained with, unless explicitly overridden in the config -- using
    # a mismatched duration is a common source of silent quality loss.
    base_duration = model.specifications.duration
    duration = cfg.get("chunk_duration") or base_duration
    if cfg.get("chunk_duration") and abs(cfg["chunk_duration"] - base_duration) > 1e-6:
        print(f"WARNING: config chunk_duration={cfg['chunk_duration']}s differs from the "
              f"base checkpoint's own duration ({base_duration}s). This is unusual -- "
              f"make sure that's intentional.")

    # max_speakers_per_chunk is pinned (not auto-estimated) so baseline and
    # augmented runs share the exact same output-head architecture -- letting
    # it auto-estimate per-run could silently make the two conditions
    # architecturally different, confounding the real vs. real+synthetic
    # comparison. 2 matches the community-1 segmentation model's own
    # pretraining setup (max_speakers_per_frame=2 by default).
    max_speakers_per_chunk = cfg.get("max_speakers_per_chunk", 2)

    task = SpeakerDiarization(
        protocol,
        duration=duration,
        max_speakers_per_chunk=max_speakers_per_chunk,
        batch_size=cfg.get("batch_size", 32),
        # num_workers controls how many CPU subprocesses decode/chunk audio in
        # parallel while the GPU is busy on the previous batch. Left at
        # pyannote's default this becomes the bottleneck once GPU compute is
        # fast (A100) and there are 1700+ synthetic files to stream from --
        # the GPU sits idle waiting on data instead of being fully utilized.
        num_workers=cfg.get("num_workers", 4),
        pin_memory=cfg.get("pin_memory", True),
    )
    model.task = task

    learning_rate = cfg.get("learning_rate", 1e-4)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=learning_rate)

    model.configure_optimizers = types.MethodType(configure_optimizers, model)

    # Monitor validation DiarizationErrorRate (not loss/val) so "best.ckpt"
    # is the checkpoint that actually minimizes the paper's own metric,
    # logged every epoch by SpeakerDiarization.validation_step -- this is
    # the standard defense against "did you just report the last epoch, or
    # select against overfitting?" with only ~15h of real training audio
    # over up to 50 epochs. ModelCheckpoint's mode defaults to "min", which
    # is correct for DER (lower is better), same as it was for loss.
    checkpoint_cb = pl.callbacks.ModelCheckpoint(
        dirpath=output_dir,
        filename="best",
        monitor="DiarizationErrorRate" if task.has_validation else None,
        save_last=True,
    )

    # 16-mixed (fp16) uses the A100's tensor cores for a real training
    # speedup. bf16-mixed would be the usual first choice (no loss-scaling
    # needed, more numerically stable) but pyannote's speaker-permutation
    # matching in SpeakerDiarization.validation_step() calls scipy's
    # linear_sum_assignment() on a .cpu().numpy() of the cost tensor --
    # NumPy has no bfloat16 dtype at all, so that conversion hard-crashes
    # with "TypeError: Got unsupported ScalarType BFloat16" the moment
    # validation runs. NumPy *does* support float16 natively, so 16-mixed
    # hits the same tensor cores without that crash. Lightning auto-handles
    # fp16 loss scaling, so this is still the safe, standard choice, not a
    # workaround. Falls back to plain fp32 automatically when no GPU is
    # available.
    default_precision = "16-mixed" if torch.cuda.is_available() else "32-true"

    callbacks = [checkpoint_cb, EpochProgress()]
    if drive_run_dir:
        callbacks.append(DriveBackupCallback(
            output_dir, drive_run_dir, every_n_epochs=args.drive_backup_every_n_epochs
        ))
        print(f"Drive backup enabled: {output_dir} -> {drive_run_dir} "
              f"(every {args.drive_backup_every_n_epochs} epoch(s))")

    trainer = pl.Trainer(
        max_epochs=cfg.get("max_epochs", 50),
        default_root_dir=output_dir,
        accelerator=cfg.get("accelerator", "auto"),
        devices=cfg.get("devices", 1),
        precision=cfg.get("precision", default_precision),
        callbacks=callbacks,
        enable_progress_bar=False,
    )
    trainer.fit(model, ckpt_path=resume_from)

    checkpoint_path = os.path.join(output_dir, "final.ckpt")
    trainer.save_checkpoint(checkpoint_path)

    with open(os.path.join(output_dir, "run_config.yaml"), "w") as f:
        yaml.dump(cfg, f)

    # Final backup so final.ckpt/run_config.yaml (only written just above,
    # after the per-epoch callback's last run) also make it to Drive without
    # waiting for the notebook's own post-training backup cell.
    if drive_run_dir:
        os.makedirs(drive_run_dir, exist_ok=True)
        subprocess.run(["rsync", "-a", "--update", f"{output_dir}/", f"{drive_run_dir}/"],
                        capture_output=True, text=True)
        print(f"Final checkpoint + config backed up to Drive: {drive_run_dir}")

    best_ckpt_path = checkpoint_cb.best_model_path or os.path.join(output_dir, "best.ckpt")
    print(f"Done. Final-epoch checkpoint: {checkpoint_path}")
    print(f"       Best-validation-DER checkpoint: {best_ckpt_path}")
    print("Report the best-validation-DER checkpoint as the paper's result (avoids "
          "reporting an overfit last epoch); final.ckpt is there if you also want a "
          "last-epoch number to show alongside it as an overfitting check.")
    print(f"Next: python3 scripts/eval/compute_der.py --checkpoint {best_ckpt_path} "
          f"--run-name {run_name} --hf-token <token>")


if __name__ == "__main__":
    main()
