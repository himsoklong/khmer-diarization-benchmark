#!/usr/bin/env python3
"""
Aggregate every experiments/<run_name>/metrics.json (all 8 of the paper's
experiments: pyannote's zero_shot/baseline + the 6 "other model" runs in
scripts/eval/other_models/) into one comparison table for the paper.

As of 2026-09-08, all 8 scripts that produce metrics.json route through
scripts/eval/other_models/common.py's score_and_save() (run_zero_shot.py
and compute_der.py were refactored to call it too, instead of duplicating
a thinner version of it), so every metrics.json shares one schema:
run_name, checkpoint, protocol, overall_der, overall_jer, per_file_der,
per_file_jer, overall_components, per_file_components. This aggregation
step doesn't need per-model special-casing -- see
scripts/eval/other_models/README.md.

overall_jer / per_file_jer is the Jaccard Error Rate (pyannote.metrics'
JaccardErrorRate) -- unlike DER, which is time-weighted (dominated by
whoever talks most), JER averages a per-reference-speaker score, so every
speaker counts equally. Reported alongside DER as a per-speaker-fairness
check, not a replacement for it.

overall_components/per_file_components is the missed detection / false
alarm / speaker confusion breakdown of DER, each as seconds and as a
fraction of total reference speech. A metrics.json from before 2026-09-08
(if any survive) may be missing overall_jer/components -- handled
gracefully (see write_components below and the .get() calls in
write_csv/write_markdown), not treated as an error.

Usage:
  python3 scripts/aggregate_results.py
  python3 scripts/aggregate_results.py --out results/der_comparison
"""
import argparse
import csv
import glob
import json
import os

# Preferred display order -- pyannote's own three experiments first (the
# paper's main before/after-fine-tuning story), then the four other-model
# zero-shot baselines in the order they were run. Any metrics.json found
# that isn't in this list is appended at the end rather than dropped, so a
# new/renamed run still shows up instead of silently disappearing.
PREFERRED_ORDER = [
    "pyannote_3_1_zero_shot",
    "zero_shot",
    "community1_finetuned",
    "precision2_zero_shot",
    "wespeaker_zero_shot",
    "speechbrain_zero_shot",
    "wav2vec2_zero_shot",
]


def load_all_metrics(experiments_dir="experiments"):
    rows = []
    for path in sorted(glob.glob(os.path.join(experiments_dir, "*", "metrics.json"))):
        with open(path) as f:
            rows.append(json.load(f))
    return rows


def ordered(rows):
    by_name = {r["run_name"]: r for r in rows}
    out = [by_name.pop(name) for name in PREFERRED_ORDER if name in by_name]
    out.extend(by_name[name] for name in sorted(by_name))  # any extras, alphabetical
    return out


def write_csv(rows, out_csv):
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run_name", "checkpoint", "overall_der", "overall_jer", "n_test_files"])
        for r in rows:
            jer = r.get("overall_jer")
            writer.writerow([
                r["run_name"],
                r["checkpoint"],
                f"{r['overall_der']:.4f}",
                f"{jer:.4f}" if jer is not None else "n/a",
                len(r.get("per_file_der", {})),
            ])


def write_markdown(rows, out_md):
    lines = [
        "| Model | Checkpoint | DER | JER |",
        "|---|---|---|---|",
    ]
    for r in rows:
        jer = r.get("overall_jer")
        jer_str = f"{jer:.4f}" if jer is not None else "n/a"
        lines.append(f"| {r['run_name']} | {r['checkpoint']} | {r['overall_der']:.4f} | {jer_str} |")
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_components(rows, out_csv, out_md):
    """DER miss/false-alarm/confusion breakdown table, for whichever runs
    have an "overall_components" key -- only runs scored via
    scripts/eval/other_models/common.py's score_and_save() (component
    breakdown added 2026-08-25) have this; an older metrics.json (e.g. one
    of pyannote's zero_shot/baseline/augmented runs, scored by the separate
    run_zero_shot.py before this field existed there) just won't show a
    components row, not an error. Writes nothing if no aggregated run has
    components, so an all-old run set doesn't produce empty output files.
    """
    with_components = [r for r in rows if "overall_components" in r]
    if not with_components:
        return False

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "run_name", "der", "missed_detection_rate", "false_alarm_rate",
            "confusion_rate", "missed_detection_seconds", "false_alarm_seconds",
            "confusion_seconds", "total_seconds",
        ])
        for r in with_components:
            c = r["overall_components"]
            writer.writerow([
                r["run_name"], f"{r['overall_der']:.4f}",
                f"{c['missed_detection_rate']:.4f}", f"{c['false_alarm_rate']:.4f}",
                f"{c['confusion_rate']:.4f}", f"{c['missed_detection_seconds']:.1f}",
                f"{c['false_alarm_seconds']:.1f}", f"{c['confusion_seconds']:.1f}",
                f"{c['total_seconds']:.1f}",
            ])

    lines = [
        "| Model | DER | Missed detection | False alarm | Confusion |",
        "|---|---|---|---|---|",
    ]
    for r in with_components:
        c = r["overall_components"]
        lines.append(
            f"| {r['run_name']} | {r['overall_der']:.4f} | "
            f"{c['missed_detection_rate']:.4f} | {c['false_alarm_rate']:.4f} | "
            f"{c['confusion_rate']:.4f} |"
        )
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")

    skipped = [r["run_name"] for r in rows if "overall_components" not in r]
    if skipped:
        print(f"(component breakdown skipped for runs without it: {', '.join(skipped)})")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments-dir", default="experiments")
    ap.add_argument("--out", default="results/der_comparison",
                    help="output path stem -- writes <out>.csv and <out>.md")
    args = ap.parse_args()

    rows = load_all_metrics(args.experiments_dir)
    if not rows:
        raise SystemExit(
            f"No experiments/*/metrics.json found under {args.experiments_dir!r} -- "
            "nothing to aggregate yet."
        )
    rows = ordered(rows)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_csv(rows, args.out + ".csv")
    write_markdown(rows, args.out + ".md")

    print(f"{len(rows)} runs aggregated:")
    for r in rows:
        jer = r.get("overall_jer")
        jer_str = f"{jer:.4f}" if jer is not None else "n/a"
        print(f"  {r['run_name']:30s} DER={r['overall_der']:.4f}  JER={jer_str}  ({r['checkpoint']})")
    print(f"\nWritten: {args.out}.csv, {args.out}.md")

    wrote_components = write_components(rows, args.out + "_components.csv", args.out + "_components.md")
    if wrote_components:
        print(f"Written: {args.out}_components.csv, {args.out}_components.md "
              f"(missed detection / false alarm / confusion breakdown)")


if __name__ == "__main__":
    main()
