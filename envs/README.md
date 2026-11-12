# Environments

| File | Used for |
|---|---|
| `requirements-main.txt` | community-1 zero-shot and fine-tuning, Precision-2, `aggregate_results.py` |
| `requirements-pyannote31.txt` | `pyannote/speaker-diarization-3.1` (cannot share an env with pyannote.audio 4.x) |
| `requirements-other-models.txt` | SpeechBrain, Wav2Vec2/XLSR-53, WeSpeaker |

The paper's runs used a single A100 GPU on Google Colab.

## WeSpeaker

WeSpeaker has no PyPI package, and its frontend imports an `s3prl` module that fails on current
torchaudio. Install it from source and apply the bundled patch:

```bash
pip install -r envs/requirements-other-models.txt
git clone --depth 1 https://github.com/wenet-e2e/wespeaker.git
cp scripts/eval/other_models/wespeaker_frontend_patch/__init__.py wespeaker/wespeaker/frontend/__init__.py
pip install -e ./wespeaker
```

The patched file is from WeSpeaker (Apache-2.0); its original copyright header is kept.
