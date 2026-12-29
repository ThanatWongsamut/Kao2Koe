# M1.1 · Pilot observations

**The saved reference worked across a process restart.** The English and Japanese first takes conveyed the intended sentences. The Thai first take was unclear. Two follow-ups using a longer Thai sentence and explicit delivery guidance conveyed the intended meaning. This is a single synthetic voice and one scene. We have not measured how often listeners recognize the same speaker across languages.

[Reproduction commands](README.md) · [Baseline settings](pilot.json) · [Follow-up instructions](variants.json)

## What we ran

VoxCPM2 designed a voice from an English description and an unrelated story about a notebook. A new process loaded the model and reused that recording for a conversation about the rain. We checked the SHA-256 digest of the saved WAV before each render. No actor recording, image, image adapter, or external inference service was used.

| First take | Seed | Audio length | Synthesis time | Listening and transcription check |
|---|---:|---:|---:|---|
| Reference | 314159 | 6.72 s | 75.03 s | English story matched the script |
| Thai | 314160 | 3.36 s | 34.87 s | Unclear words. Failed the content check |
| English | 314161 | 3.36 s | 26.88 s | Matched the intended line |
| Japanese | 314162 | 4.16 s | 52.30 s | Matched the intended line, with softer delivery |

Times include synthesis and audio checks but exclude model loading. They reflect one local run under varying machine load. Every file was finite, mono, 48 kHz, 24-bit PCM and below full scale. The Thai result shows why those checks alone are insufficient.

## Follow-ups

We kept the baseline intact. Every follow-up used the same reference WAV. The IDs below match the entries in `variants.json`.

| ID | Length | What changed | Observation |
|---|---:|---|---|
| th2 | 2.08 s | Bangkok accent instruction, same seed | Clearer second half. First word uncertain |
| th3 | 2.88 s | Seed only | First word still uncertain |
| th4 | 1.76 s | New seed and Chinese delivery instruction | Rushed opening |
| th5 | 3.52 s | Slower English delivery instruction | The recognizer heard วัน instead of ฝน |
| ja2 | 4.00 s | Japanese delivery requested in English | Wording remained correct, delivery still soft |
| th6 | 2.88 s | Slower Chinese delivery instruction | Same opening substitution as th5 |
| th7 | 2.40 s | Same seed and guidance as th2, longer wording | Matched the revised sentence |
| th8 | 2.56 s | Revised sentence with Thai guidance and seed 42 | Matched the revised sentence |

The original line was **ฝนหยุดแล้ว ไปเดินเล่นกันไหม**. The revised line was **ตอนนี้ฝนหยุดตกแล้ว เราไปเดินเล่นกันไหม** (“It’s stopped raining now. Shall we go for a walk?”). Moving ฝน away from the beginning coincided with better recognition. Several words changed, so this does not isolate the cause. Compare th2 with th7 for the closest wording comparison.

For a listening set use **th7, en, ja**. This selection includes a retry and must be kept separate from first-take statistics. The first Japanese delivery sounds softer than English. Use blinded listener tests to assess identity and native pronunciation before drawing broader conclusions.

## Verification and limitations

- Local rendering used macOS on Apple Silicon, CPU BF16, Python 3.12.12, voxcpm 2.0.3, PyTorch 2.14.0, Transformers 5.16.1, NumPy 2.5.2, SoundFile 0.14.0 and huggingface-hub 1.30.0. An initial MPS attempt was stopped during model loading due to memory and swap pressure. All reported clips used the CPU.
- The reference digest for this run was `5e6be3b7358cbb619cb914e94c22289ec36e2fda95bc51122c27cd5bd5475002`. Check hashes within a run. Other versions and machines may generate different samples.
- We listened to the clips and spot-checked the words using a separate local Whisper medium model (openai-whisper 20231117). Greedy decoding used the expected language, no transcript prompt and no timestamps. A second check included 0.5 seconds of leading silence for short lines. Japanese 止んだ and やんだ are equivalent here. Automated recognition may itself mishear a word.
- No native-speaker panel, independent speaker-verification score, or naturalness rating was collected. The next test should counterbalance reference languages, use similar-sounding distractors and record first-take failures separately from retries.
