# Non-default systems

Each script scores one system zero-shot on the test split with the same protocol as
`scripts/eval/run_zero_shot.py` (pyannote.metrics DER/JER, zero collar, overlap scored,
UEM applied) and writes `experiments/<run_name>/metrics.json` in the shared schema used by
`scripts/aggregate_results.py`.

| Script | System | Notes |
|---|---|---|
| `pyannote_3_1_zero_shot.py` | `pyannote/speaker-diarization-3.1` | Needs its own environment (`pyannote.audio~=3.1.1`, see `envs/requirements-pyannote31.txt`) |
| `precision2_zero_shot.py` | pyannoteAI Precision-2 (hosted API) | Needs `PYANNOTEAI_API_KEY`. Billed per audio hour |
| `wespeaker_zero_shot.py` | WeSpeaker (`english` model) | Uses `wespeaker_frontend_patch/` (Apache-2.0, from WeSpeaker) |
| `speechbrain_zero_shot.py` | SpeechBrain VAD + ECAPA-TDNN + spectral clustering | |
| `wav2vec2_zero_shot.py` | XLSR-53 embeddings + Silero VAD + spectral clustering | |

Shared helpers (protocol loading, scoring, output schema) live in `common.py`.
Hyperparameters are fixed defaults, not tuned on the dev split.
