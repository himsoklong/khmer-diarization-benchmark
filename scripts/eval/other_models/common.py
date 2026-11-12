"""
Shared helpers for the "other models" zero-shot diarization experiments
(SpeechBrain, Wav2Vec2, WeSpeaker, NeMo Sortformer) -- run alongside the
pyannote experiments (scripts/eval/run_zero_shot.py etc.) as extra rows in
the same comparison table.

Design mirrors scripts/eval/run_zero_shot.py on purpose: same protocol
("KhmerPodcast.SpeakerDiarization.Benchmark"), same DER scoring
(pyannote.metrics.DiarizationErrorRate against the real test split with the
UEM applied), same experiments/<run_name>/metrics.json output shape -- so
results/ can aggregate all of them (pyannote + these) with one script later.

Three of the four models (SpeechBrain, Wav2Vec2, WeSpeaker) are embedding
extractors bolted onto a VAD + clustering pipeline built here. To make the
embedding-backbone comparison as apples-to-apples as possible, SpeechBrain
and Wav2Vec2 share the exact same VAD-windowing + spectral clustering code
below -- only the embedding model differs between them. WeSpeaker uses its
own full pipeline (its own VAD + its own clustering) because that's how the
toolkit ships and is meant to be used zero-shot; forcing it through our
windowing code would defeat the point of testing it as its own system.
NeMo Sortformer is fully end-to-end (no separate VAD/embedding/clustering
step at all) and lives in nemo_sortformer_zero_shot.py using only its own
`.diarize()` call, which is why it's not routed through this module.

Known simplification (documented, not an oversight, consistent with how
configs/*.yaml flags unt-uned hyperparameters elsewhere in this project):
window_secs/hop_secs/p_val below are reasonable defaults, not tuned on the
Khmer dev set. If time allows, sweep p_val on the dev split the same
way configs/sweep_*.yaml is meant to for the pyannote fine-tune.
"""
import json
import os

import numpy as np
import torch
from pyannote.core import Annotation, Segment
from pyannote.database import FileFinder, registry
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate

REAL_TEST_PROTOCOL = "KhmerPodcast.SpeakerDiarization.Benchmark"

# Shared VAD-windowing + clustering defaults (SpeechBrain / Wav2Vec2 only).
WINDOW_SECS = 1.5
HOP_SECS = 0.75
MIN_WINDOW_SECS = 0.25
MIN_SPEAKERS = 1
MAX_SPEAKERS = 6
P_VAL = 0.05  # affinity-matrix pruning percentile for spectral clustering


def load_test_protocol(database_yml="pyannote/database.yml", protocol=REAL_TEST_PROTOCOL):
    registry.load_database(database_yml)
    # FileFinder() resolves to a pathlib.Path, not a str. Several libraries
    # used across these four scripts don't accept a Path where they expect
    # a str -- e.g. speechbrain.inference.VAD.get_speech_segments() ->
    # speechbrain.utils.data_utils.split_path() does `"/" in src`, which
    # raises `TypeError: argument of type 'PosixPath' is not iterable` on a
    # Path. Wrapping FileFinder() to stringify its result fixes this once,
    # centrally, for every script that gets file["audio"] via this function
    # (speechbrain_zero_shot.py, wav2vec2_zero_shot.py, wespeaker_zero_shot.py,
    # nemo_sortformer_zero_shot.py) instead of needing a str() cast in each.
    file_finder = FileFinder()
    return registry.get_protocol(
        protocol, preprocessors={"audio": lambda file: str(file_finder(file))}
    )


def windows_from_vad_segments(vad_segments, window_secs=WINDOW_SECS, hop_secs=HOP_SECS,
                              min_window_secs=MIN_WINDOW_SECS):
    """vad_segments: iterable of (start_sec, end_sec) speech regions.
    Returns a flat, time-ordered list of (start_sec, end_sec) sub-windows,
    fixed-length with overlap, one per embedding to extract -- same idea as
    scripts/eval's WeSpeaker equivalent (diar_window_secs/diar_period_secs),
    just done directly in seconds instead of frame indices.
    """
    windows = []
    for start, end in vad_segments:
        start, end = float(start), float(end)
        if end - start < min_window_secs:
            continue
        if end - start <= window_secs:
            windows.append((start, end))
            continue
        t = start
        while t + min_window_secs < end:
            w_end = min(t + window_secs, end)
            windows.append((t, w_end))
            t += hop_secs
    return windows


def spectral_cluster(embeddings, min_speakers=MIN_SPEAKERS, max_speakers=MAX_SPEAKERS,
                     p_val=P_VAL):
    """embeddings: (n_windows, dim) array -> (n_windows,) int cluster labels.
    Number of speakers is estimated automatically (eigengap), not oracle --
    this is what "zero-shot" means here: no ground-truth speaker count is
    given to any of these pipelines, same as the pyannote zero-shot run.
    """
    from speechbrain.processing.diarization import Spec_Clust_unorm

    if len(embeddings) == 1:
        return np.array([0])

    clusterer = Spec_Clust_unorm(min_num_spkrs=min_speakers, max_num_spkrs=max_speakers)
    clusterer.do_spec_clust(np.asarray(embeddings), k_oracle=None, p_val=p_val)
    return clusterer.labels_


def merge_windows_to_segments(uri, windows, labels):
    """(start,end) windows + per-window cluster label -> merged (uri, begin, end, label)
    tuples, collapsing consecutive same-label windows (and splitting ties at
    the overlap midpoint when adjacent windows disagree) -- same algorithm as
    wespeaker.diar.make_rttm.merge_segments, reimplemented here so this module
    has no import-time dependency on the wespeaker package.
    """
    if not windows:
        return []
    merged = []
    begin, end, label = windows[0][0], windows[0][1], labels[0]
    for (b, e), la in zip(windows[1:], labels[1:]):
        if b <= end and la == label:
            end = max(end, e)
        elif b > end:
            merged.append((uri, begin, end, label))
            begin, end, label = b, e, la
        else:  # overlapping windows, different label -> split at the midpoint
            pivot = (b + end) / 2.0
            merged.append((uri, begin, pivot, label))
            begin, end, label = pivot, e, la
    merged.append((uri, begin, end, label))
    return merged


def segments_to_annotation(uri, merged_segments):
    annotation = Annotation(uri=uri)
    for (_uri, begin, end, label) in merged_segments:
        if end > begin:
            annotation[Segment(begin, end)] = f"speaker_{label}"
    return annotation


def _components_dict(components):
    """pyannote.metrics' detailed dict uses space-separated keys ('false
    alarm', 'missed detection') and reports raw seconds. Reshape into
    underscore-keyed seconds + rate-of-total pairs, which is friendlier for
    both the paper's tables and any downstream json.load() consumer -- and
    matches the miss/false-alarm/confusion breakdown DER is actually made
    of (DER = (confusion + false_alarm + missed_detection) / total).
    """
    total = components["total"]
    out = {}
    for key in ("total", "correct", "confusion", "false alarm", "missed detection"):
        underscored = key.replace(" ", "_")
        out[f"{underscored}_seconds"] = components[key]
        if underscored != "total":
            out[f"{underscored}_rate"] = (components[key] / total) if total else 0.0
    return out


def score_and_save(run_name, checkpoint_desc, protocol, get_hypothesis, database_yml="pyannote/database.yml"):
    """get_hypothesis(file) -> pyannote.core.Annotation for one test file.
    Loops the real test split, scores DER against file["annotation"] with
    file["annotated"] as the UEM (same as run_zero_shot.py), writes
    experiments/<run_name>/metrics.json in the same schema pyannote's own
    zero-shot/baseline runs use, plus:
      - a component breakdown (missed detection / false alarm / speaker
        confusion, each as seconds and as a fraction of total reference
        speech) -- what DER is actually made of, useful for e.g. "did
        fine-tuning fix missed speech or speaker confusion specifically"
      - Jaccard Error Rate (JER, added 2026-09-08) -- unlike DER, which is
        time-weighted (dominated by whoever talks the most), JER averages
        an intersection-over-union score per REFERENCE SPEAKER, so every
        speaker counts equally regardless of how much they talk. Useful as
        a per-speaker-fairness check alongside DER, and it never exceeds
        100% (DER can, if there's enough false alarm). Same Hungarian
        label-mapping approach as DER, same pyannote.metrics version
        already pinned for this project -- no new dependency.
    All additive on top of the overall_der/per_file_der numbers earlier
    experiments already relied on -- doesn't change or remove existing
    keys aggregate_results.py reads.
    """
    metric = DiarizationErrorRate()
    jer_metric = JaccardErrorRate()
    per_file = {}
    per_file_components = {}
    per_file_jer = {}
    for file in protocol.test():
        hypothesis = get_hypothesis(file)
        reference = file["annotation"]
        uem = file.get("annotated")
        components = metric(reference, hypothesis, uem=uem, detailed=True)
        der = components[metric.metric_name()]
        jer = jer_metric(reference, hypothesis, uem=uem)
        per_file[file["uri"]] = der
        per_file_components[file["uri"]] = _components_dict(components)
        per_file_jer[file["uri"]] = jer
        print(f"  {file['uri']}: DER={der:.4f}  JER={jer:.4f}  "
              f"(miss={components['missed detection']:.2f}s, "
              f"FA={components['false alarm']:.2f}s, "
              f"conf={components['confusion']:.2f}s, "
              f"total={components['total']:.2f}s)")

    overall = abs(metric)
    overall_jer = abs(jer_metric)
    overall_components = _components_dict(metric.accumulated_)
    result = {
        "run_name": run_name,
        "checkpoint": checkpoint_desc,
        "protocol": REAL_TEST_PROTOCOL,
        "overall_der": overall,
        "overall_jer": overall_jer,
        "overall_components": overall_components,
        "per_file_der": per_file,
        "per_file_jer": per_file_jer,
        "per_file_components": per_file_components,
    }
    out_dir = os.path.join("experiments", run_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "metrics.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nOverall DER ({run_name}): {overall:.4f}   Overall JER: {overall_jer:.4f}")
    print(f"  missed detection: {overall_components['missed_detection_rate']:.4f} "
          f"({overall_components['missed_detection_seconds']:.1f}s)")
    print(f"  false alarm:      {overall_components['false_alarm_rate']:.4f} "
          f"({overall_components['false_alarm_seconds']:.1f}s)")
    print(f"  confusion:        {overall_components['confusion_rate']:.4f} "
          f"({overall_components['confusion_seconds']:.1f}s)")
    print(f"Written: {out_path}")
    return result


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
