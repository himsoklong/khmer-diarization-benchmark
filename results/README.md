# Results

Test split: 7 files, 4 episodes, 3.43 h. DER and JER from `pyannote.metrics` at default settings
(zero collar, overlapped speech scored, UEM applied), aggregated as total error over total
reference time. All values in %.

| System | Setting | DER | JER | Miss | False alarm | Confusion |
|---|---|---|---|---|---|---|
| pyannote 3.1 † | zero-shot | **5.70** | **6.72** | 1.02 | 3.15 | **1.53** |
| pyannote community-1 | zero-shot | 5.97 | 7.95 | **1.00** | 3.12 | 1.86 |
| pyannote community-1 | fine-tuned segmentation | 5.79 | 7.34 | 1.94 | **2.28** | 1.57 |
| pyannoteAI Precision-2 | zero-shot (API) | 9.46 | 11.57 | 3.00 | 4.53 | 1.93 |
| WeSpeaker | zero-shot | 12.71 | 14.49 | 6.78 | 3.94 | 1.98 |
| SpeechBrain ECAPA-TDNN | zero-shot | 19.34 | 22.21 | 3.10 | 13.73 | 2.51 |
| Wav2Vec2 / XLSR-53 | zero-shot | 69.26 | 80.14 | 6.78 | 3.94 | 58.54 |

† pyannote 3.1 produced the pre-labels that annotators corrected, so its score is not independent
of the references. See the paper, Section 5.

## Per-file DER (%), sorted by overlap

| File | Speakers | Overlap | community-1 | fine-tuned | WeSpeaker | SpeechBrain |
|---|---|---|---|---|---|---|
| record-0010_part1 | 4 | 0.0 | 5.0 | 5.0 | 9.9 | 11.9 |
| record-0038_part1 | 3 | 0.7 | 5.3 | 4.9 | 9.8 | 16.8 |
| record-0003_part2 | 2 | 0.9 | 2.7 | 4.2 | 8.5 | 19.3 |
| record-0003_part4 | 2 | 1.0 | 5.5 | 3.9 | 11.9 | 26.1 |
| record-0003_part1 | 2 | 1.4 | 4.6 | 2.9 | 9.9 | 16.8 |
| record-0027_part1 | 3 | 7.7 | 6.2 | 7.4 | 18.5 | 22.6 |
| record-0027_part2 | 3 | 9.9 | 11.7 | 11.3 | 19.0 | 22.6 |

## Files here

- `hyp/community1_zero_shot/`, `hyp/community1_finetuned/`: system output RTTMs for the test
  split, so you can rescore them without re-running the models.
- `community1_finetuned_extra_metrics.json`: the fine-tuned model under other scoring settings
  (±0.25 s collar, overlap excluded, overlap-only, single-speaker-only).

Rescore a hypothesis directory:

```python
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate
der = DiarizationErrorRate()
for uri in open("data/lists/test.lst").read().split():
    ref = load_rttm(f"data/rttm/{uri}.rttm")[uri]
    hyp = load_rttm(f"results/hyp/community1_finetuned/{uri}.rttm")[uri]
    uem = load_uem(f"data/uem/{uri}.uem")[uri]
    der(ref, hyp, uem=uem)
print(f"DER = {abs(der):.4f}")
