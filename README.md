# Kao2Koe · 顔から声へ

**From character art to a voice that speaks Thai, English, and Japanese.**

Kao2Koe explores how to cast a voice from an anime illustration, a realistic portrait, or a character sheet (設定資料). The goal is to let creators audition several original voices, pick one, and keep that character recognizable across languages and scenes.

**Current milestone** · [M1.2 — Speaker similarity](experiments/m1_2_similarity/README.md) measured the [M1.1 synthetic voice](experiments/m1_voice_identity/README.md) against its English reference. WavLM cosine similarity was 0.733 for Thai, 0.965 for English and 0.714 for Japanese in the listening set. Thai used a retry. Only English ranked the original recording ahead of both alternatives generated from the same voice description. The [research plan](docs/research-plan.md) describes how to test whether listeners recognize the speaker.

## Run the pilot

From the repository root, using a fresh Python 3.12 environment, run the following commands. The first synthesis downloads the pinned VoxCPM2 checkpoint if needed.

```sh
python -m pip install -e '.[voxcpm]'
python -m kao2koe.pilot design --device cpu
python -m kao2koe.pilot render --device cpu
python -m kao2koe.verify --preview
```

Listen to `runs/m1.1/preview.wav` for the unedited first takes in Thai, English, then Japanese. The [pilot observations](experiments/m1_voice_identity/results.md) explain why Thai needs a follow-up and how to reproduce it. Generated audio remains local.

To score the three first takes against each other and the saved reference, run the following commands after the pilot. The [full experiment](experiments/m1_2_similarity/README.md#reproduce-the-run) also includes the listening set, alternate takes and four comparison recordings.

```sh
python -m pip install -e '.[similarity]'
python -m kao2koe.similarity --out runs/first-take-scores
```

## What a creator would do

1. Upload a portrait or character sheet. A single image is enough to start.
2. Hear three voices read the same line and choose the one that fits.
3. Save the chosen voice and use it for new dialogue in any of the three languages.

For example, a creator could listen for the same speaker across these lines.

| Language | Audition line |
|---|---|
| Thai | ฝนหยุดแล้ว ไปเดินเล่นกันไหม |
| English | The rain stopped. Want to go for a walk? |
| Japanese | 雨がやんだね。散歩に行かない？ |

## How we plan to test it

**Voice consistency comes first.** We plan to start with 12 approved reference voices, four per language. Listeners will compare the same speaker across all nine reference and output language combinations. Native speakers will also assess pronunciation and naturalness.

**Casting comes next.** A 24-character pilot will compare portraits with full character sheets. We’ll test whether a learned image adapter helps listeners find a better fit than a written voice description alone.

## Proposed model

| Step | Approach |
|---|---|
| Prepare references | Keep the original artwork. Where permitted, offer [MiniMax H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) to help creators prepare an optional sheet. |
| Read the design | Use [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-512) to encode the original image and available views separately. |
| Generate auditions | Train a small adapter to turn visual features into a sequence of reference vectors for [VoxCPM2](https://github.com/OpenBMB/VoxCPM). Keep both base models frozen. |
| Reuse a voice | Save the approved WAV and its transcript. Use that recording as the reference for each new line, even after reopening the project. |

## License and data

Kao2Koe’s original code and documentation, including the [research plan](docs/research-plan.md), are licensed under the [Apache License, Version 2.0](LICENSE). Third-party materials retain their own terms. Any future dataset or model weights will have separate release terms.

The study will use independently sourced artwork and recordings with permission for the intended uses. A realistic portrait is a prompt for an original casting choice. The project does not aim to recover a real person’s voice from their appearance.

- [Third-party notices](THIRD_PARTY_NOTICES.md) identify the proposed models and their licenses, including restrictions on MiniMax H3-Image.
- [Data policy](docs/data-policy.md) covers consent, training eligibility, storage, withdrawal, and release review. Please keep recordings, portraits, and consent forms out of public issues and pull requests.
