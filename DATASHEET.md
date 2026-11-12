# Datasheet: Khmer Podcast Diarization Benchmark

## Summary

| Split | Files | Episodes | Duration | Overlap | Speakers per file (2 / 3 / 4 / 5) | Use in the paper |
|---|---|---|---|---|---|---|
| Train | 35 | 20 | 15.32 h | 3.49% | 15 / 9 / 9 / 2 | fine-tuning |
| Development | 4 | 2 | 1.96 h | 2.73% | 2 / 1 / 1 / 0 | checkpoint selection |
| Test | 7 | 4 | 3.43 h | 3.13% | 3 / 3 / 1 / 0 | all reported results |
| **Total** | **46** | **26** | **20.71 h** | | 20 / 13 / 11 / 2 | |

Overlap is overlapped speech as a share of speech time.

## Source and collection

- Khmer podcast, discussion and debate episodes from YouTube, chosen for multi-party conversation
  and a range of speaking styles.
- Downloaded with yt-dlp and converted with FFmpeg to 16 kHz, mono, 16-bit PCM WAV. No denoising
  or loudness normalisation.
- Each episode was cut into parts of about 30 minutes (3.8–30.9 min, mean 27.0 min). File IDs
  have the form `record-NNNN_partK`, where `NNNN` is an internal episode index and not a YouTube ID.
- Speech is Khmer with occasional English words, mostly loanwords. Code-switched speech is
  labelled like any other speech.

## Annotation

- Each part was pre-labelled by `pyannote/speaker-diarization-3.1` (zero-shot) in Label Studio.
  A human annotator then listened to the recording and corrected boundaries and speaker labels
  following written guidelines. A second reviewer spot-checked every file.
- Each speaker was annotated on a separate tier, so overlapping speech has one segment per active
  speaker.
- Music, jingles and other non-voice audio are unlabelled and scored as non-speech. Short regions
  the annotator could not attribute to a speaker carry no label and are also scored as non-speech.
- Short back-channels ("yes", "umm") were labelled where the annotator caught them, but not
  exhaustively.
- Annotated speech covers 89.8% of the audio on average. The median segment lasts 2.5 s. The
  dominant speaker accounts for 62% of a file's speech on average.

## File formats

- `data/rttm/<uri>.rttm`: standard RTTM (`SPEAKER <uri> 1 <onset> <duration> <NA> <NA> <label> <NA> <NA>`).
- `data/uem/<uri>.uem`: scored region, `<uri> 1 <start> <end>`.
- `data/lists/{train,dev,test}.lst`: one file ID per line.
- Speaker labels (`SPEAKER_00`, …) are numbered independently in each file. The same label in two
  files does not necessarily denote the same person.

## Splits

Splits are made at the episode level: no episode contributes audio to more than one split.
Development and test were balanced for overlap ratio and speaker coverage.

## Known limitations

- **References are seeded by pyannote 3.1.** Results for pyannote-family systems are not
  independent of the references (see the paper, Section 5).
- Small test set (3.43 h, 4 episodes), and a small number of channels and speakers overall.
- Back-channels are labelled incompletely.
- Some recordings contain clipping and background music.
- The development split was used only for checkpoint selection. No pipeline hyperparameters
  were tuned.

## Privacy and access

- No YouTube identifiers, speaker names or personal metadata are released.
- **Test audio:** released unchanged, through a gated Hugging Face dataset with manual approval,
  so that the paper's results can be reproduced.
- **Train and development audio:** available for non-commercial research on request.
- Copyright in the recordings remains with their original owners. Takedown requests:
  soklong.him@cadt.edu.kh.
