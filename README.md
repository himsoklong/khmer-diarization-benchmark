# Khmer Podcast Diarization Benchmark

The first public speaker diarization benchmark for **Khmer**: 20.71 hours of natural,
multi-speaker podcast conversation with human-corrected, speaker-attributed RTTM references,
plus code to reproduce every result in the ACET 2026 paper.

> S. Him, P. Veng and S. Leang. *Feasibility of Khmer Speaker Diarization: A Podcast Benchmark
> and Baseline Evaluation.* ASEAN Conference on Emerging Technologies (ACET), 2026.

| Split | Files | Episodes | Duration | Overlap | Annotations | Audio |
|---|---|---|---|---|---|---|
| Train | 35 | 20 | 15.32 h | 3.49% | ✅ in this repo | on request |
| Development | 4 | 2 | 1.96 h | 2.73% | ✅ in this repo | on request |
| Test | 7 | 4 | 3.43 h | 3.13% | ✅ in this repo | ✅ [gated on Hugging Face](https://huggingface.co/datasets/longhim99/khmer-diarization-benchmark) |

See [DATASHEET.md](DATASHEET.md) for how the data was collected and annotated, and its limitations.

## Results on the test set

DER and JER in %, zero collar, overlapped speech scored.

| System | Setting | DER | JER |
|---|---|---|---|
| pyannote 3.1 † | zero-shot | **5.70** | **6.72** |
| pyannote community-1 | zero-shot | 5.97 | 7.95 |
| pyannote community-1 | fine-tuned segmentation | 5.79 | 7.34 |
| pyannoteAI Precision-2 | zero-shot (API) | 9.46 | 11.57 |
| WeSpeaker | zero-shot | 12.71 | 14.49 |
| SpeechBrain ECAPA-TDNN | zero-shot | 19.34 | 22.21 |
| Wav2Vec2 / XLSR-53 | zero-shot | 69.26 | 80.14 |

† The references were made by correcting pyannote 3.1 output, so pyannote-family scores are not
independent of the references. [results/](results/README.md) has the error breakdown, per-file
DER and system outputs.

## Repository layout

```
data/          RTTM, UEM and split lists for all 46 files (audio not included)
pyannote/      database.yml defining the KhmerPodcast.SpeakerDiarization.Benchmark protocol
configs/       fine-tuning recipe used in the paper
scripts/
  download_test_set.py          fetch + verify the gated test audio
  eval/run_zero_shot.py         pyannote community-1, zero-shot
  eval/compute_der.py           score a fine-tuned checkpoint
  eval/other_models/            pyannote 3.1, Precision-2, WeSpeaker, SpeechBrain, Wav2Vec2
  train/finetune_segmentation.py
  aggregate_results.py          collect experiments/*/metrics.json into one table
envs/          requirement files (some systems need separate environments)
results/       paper results, per-file DER, system output RTTMs
```

## Quick start: reproduce the zero-shot results

1. **Get the test audio.** Request access on the
   [Hugging Face dataset page](https://huggingface.co/datasets/longhim99/khmer-diarization-benchmark).
   Requests are reviewed manually. Once you're approved:

   ```bash
   git clone https://github.com/himsoklong/khmer-diarization-benchmark
   cd khmer-diarization-benchmark
   pip install -r envs/requirements-main.txt
   export HF_TOKEN=hf_...   # also accept the terms of pyannote/speaker-diarization-community-1
   python scripts/download_test_set.py
   ```

2. **Run a system.** Each run writes `experiments/<run_name>/metrics.json`.

   ```bash
   python scripts/eval/run_zero_shot.py                          # community-1
   python scripts/eval/other_models/speechbrain_zero_shot.py      # see envs/README.md per system
   python scripts/aggregate_results.py                           # -> results/der_comparison.{md,csv}
   ```

You can also rescore the bundled outputs in `results/hyp/` without running any model.

## Fine-tuning

Fine-tuning needs the train and development audio (see below). Put it in `data/audio/`, then:

```bash
python scripts/train/finetune_segmentation.py --config configs/finetune_community1.yaml
python scripts/eval/compute_der.py --checkpoint experiments/finetune_community1/best.ckpt \
    --run-name community1_finetuned
```

The recipe is Adam at 1e-4, batch size 128, up to 50 epochs, with the checkpoint chosen by dev
DER. The paper's run used one A100. Training is not bit-for-bit reproducible, so expect small
differences from 5.79%.

## Getting the train and development audio

The train and development audio is available for non-commercial research on request. Email
**soklong.him@cadt.edu.kh** with your name, affiliation and intended use.

## Licence

- **Code:** [MIT](LICENSE).
- **Annotations** (`data/`): [CC BY-NC 4.0](DATA_LICENSE.md).
- **Audio:** sourced from public YouTube podcasts. Copyright remains with the original owners and
  no licence is granted. Access is for non-commercial research only, under the terms in
  [DATA_LICENSE.md](DATA_LICENSE.md).
- **Takedown:** content owners who want a recording removed can contact soklong.him@cadt.edu.kh.

## Citation

```bibtex
@inproceedings{him2026khmerdiarization,
  title     = {Feasibility of Khmer Speaker Diarization: A Podcast Benchmark and Baseline Evaluation},
  author    = {Him, Soklong and Veng, Ponleur and Leang, Sotheara},
  booktitle = {Proceedings of the ASEAN Conference on Emerging Technologies (ACET)},
  year      = {2026},
  address   = {Phnom Penh, Cambodia}
}
```

## Acknowledgements

Annotation was carried out at the Institute of Digital Research and Innovation (IDRI), Cambodia
Academy of Digital Technology (CADT), using Label Studio. Baselines build on pyannote.audio,
SpeechBrain, WeSpeaker and Hugging Face Transformers.
