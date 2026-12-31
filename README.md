# Kao2Koe · 顔から声へ

**From character art to a voice that speaks Thai, English, and Japanese.**

Kao2Koe explores how to cast a voice from an anime illustration, a realistic portrait, or a character sheet (設定資料). The goal is to let creators audition several original voices, pick one, and keep that character recognizable across languages and scenes.

**M3.9 · One voice across styles** — [Paired audition results](experiments/m3_9_auditions/README.md). One AI reviewer chose the same voice for 7 of 12 anime and realistic pairs. Four pairs had different favorites and one had a pick for only one style. A Thai favorite contained extra speech. Human listening is the next check.

**M3.8 · Portraits for voice auditions** — [Review of all 24 character pairs](experiments/m3_8_pairs/README.md). With Qwen-Image-2512 and the revised TV anime prompt, 15 pairs passed the portrait checks, up from five in M3.4. Fourteen qualified for private auditions. Start human review with the 12 that also matched across styles on center crops. Voice fit remains untested.

**M3.7 · TV anime prompt comparison** — [Visual findings and prompts](experiments/m3_7_anime/README.md). We compared 63 matched anime portraits on Qwen-Image-2512. The revised wording produced cleaner contours, flatter shadows and broader hair highlights. We recommend it for the next anime pilot, with a visual check for age, haircuts and markings. Realistic prompts stay unchanged.

**M3.6 · Qwen-Image-2512** — [License check and 186 matched comparisons](experiments/m3_6_checkpoint/README.md). The pinned release declares Apache 2.0. Full visual passes rose from 20 to 74 and lower-right flags fell from 116 to zero. Other quality failures rose from 5 to 17. Use 2512 for the next pilot and keep reviewing portraits before voice pairing.

**M3.5 · Controlled prompt experiments** — [Paired results and reproduction](experiments/m3_5_prompts/README.md). A shorter photo description reduced corner marks from 15/18 to 13/18 without increasing full passes. Both gains came from one seed. Across 48 targeted rewrites, clear matches rose from 9 to 14. The silver bun and white streak improved. The pixie cut regressed.

**M3.4 · Paired portraits for 24 characters** — [Results and reproduction](experiments/m3_4_cast/README.md). We reviewed 144 Qwen-Image candidates and selected 24 anime–realistic pairs. SigLIP 2 matched all 48 selected portraits across styles, falling to 42/48 on center crops. Only five pairs passed visual review. Faint corner marks appeared on 65 of 72 realistic candidates. No voices were assigned.

**M3.3 · Qwen-Image portrait pilot** — [Results and reproduction](experiments/m3_3_portraits/README.md). SigLIP 2 matched all 24 portraits to the correct brief across anime and realistic styles, even after excluding the matching seed. Visual review found all four requested cues and no visible corner mark in 12 portraits. Only two of four briefs had a passing image in both styles. No training pairs were created.

**M3.2 · Portrait generator licenses** — [Compare ten alternatives and check the release evidence](experiments/m3_2_generators/README.md). Qwen-Image is the proposed local generator for both anime and realistic portraits. NVIDIA Cosmos explicitly addresses output training with attribution. H3-Image stays outside model development. No images or training pairs were created in this review.

**M3.1 · Training data audit** — [Source checks, measurements and pilot proposal](experiments/m3_1_datasets/README.md). AItuber links 195 Japanese personas to multiple lines per voice. LAION offers 1,336 synthetic character demos with predominantly English speech. Both need artwork and independent casting judgments. We also checked 11,255 anime avatar records and 7,442 actor video–audio matches. No pairs have entered training.

**M2.9 · Adaptive pitch and age cues** — [Paired results and English audio investigation](experiments/m2_9_adaptive/README.md). Across all 24 characters, estimated age error fell from 17.81 to 13.26 years and in-range voices rose from 44 to 49 of 72. Tempo matches fell from 45 to 37. English audio tags were associated with lower high-frequency energy in some masters. The revised blind player records which side sounds worse and why.

**M2.8 · Age, personality and voice variety** — [Paired comparison and private reviewer](experiments/m2_8_casting/README.md). We used 72 prior listening choices to revise prompts and produced 216 new takes for 24 characters. With the original selector, estimated age error fell from 20.94 to 16.85 years. The experimental selector matched more requested tempos and pitch orders. Perceived personality and variety still need listening judgments.

**M2.7 · Gender-aware voice generation** — [Paired results and reproduction](experiments/m2_7_presentation/README.md). An explicit, optional VoxCPM2 cue increased characters with a presentation-aligned candidate from 17 to 22 of 24. Possible mismatches fell from 20 to 2 of 72, with 25 uncertain. Median speaker similarity within trios also rose. Human preference remains untested.

**M2.6 · Character–voice compatibility** — [Results and review method](experiments/m2_6_compatibility/README.md). Across 24 synthetic characters, 17 had a candidate aligned with a provisional presentation target and seven had one ranked first. The automated screen flagged 20 of 72 clips for possible gender mismatch and left 28 uncertain. Listener preference remains open.

**M2.5 · Voice auditions** — [Experiment and results](experiments/m2_5_auditions/README.md). We generated 216 VoxCPM2 takes for 24 synthetic characters and selected three candidates per character. Of 72 selected recordings, 27 need wording review, including all 24 Thai takes. Portraits and audio remain private.

**M2.4 · Image-to-voice descriptions** — [Run the casting baseline](experiments/m2_4_descriptions/README.md). Frozen SigLIP 2 ranks 12 written directions, returning three VoxCPM2 prompts per language for each input case. One direction led 8 of 10 geometric cases. Three test clips rendered successfully, with a Thai transcription discrepancy. Character fit remains untested.

**M2.3 · SigLIP 2 features** — [Run the frozen image encoder](experiments/m2_3_siglip/README.md). Extract a 768-value vector for each selected portrait or panel. Two CPU runs on 16 geometric test images produced identical caches. Character images require separate feature-extraction approval.

**M2.2 · Portrait and 設定資料 preprocessing** — [Run the offline example](experiments/m2_2_preprocessing/README.md) or [download the box picker](experiments/m2_2_preprocessing/mark.html). Prepare 512 × 512 views from a portrait, a regular grid or hand-marked panels. Missing views stay empty. Four geometric test cases produced 16 reproducible PNGs.

**M2.1 · Character references** — [Collection report](experiments/m2_1_characters/README.md). We collected 12 anime and 12 realistic synthetic portraits for private inspection. Each style has four planned auditions per language. All 24 files passed integrity checks. The owner subsequently verified private M2.5 audition uses. Study and training permissions remain separate.

**M1 complete · Automated speech baseline** — [M1.7 final report](experiments/m1_7_validation/README.md). Across 1,080 takes of 30 new lines, the frozen selector chose 360 clips. Compared with using seed 42, matches on the separate Whisper small check rose from **154 to 179**. ECAPA retrieved the intended voice in **359/360** selected clips and WavLM in **257/360**. There were 132 review flags, including spelling differences. Native listening and second-generator evaluation remain open.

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

## Run the 12-voice benchmark

Use the same environment with both extras installed. This run generates 12 references and 36 outputs locally. Review the [M1.3 protocol and findings](experiments/m1_3_benchmark/README.md) for the reference selection procedure and limitations.

```sh
python -m pip install -e '.[voxcpm,similarity]'
python -m kao2koe.benchmark design
python -m kao2koe.benchmark screen
# Listen to the references and check runs/m1.3/screen/references.csv.
python -m kao2koe.benchmark render
python -m kao2koe.benchmark score
```

## Compare speaker encoders

With the original M1.3 audio and manifests, use a fresh Python 3.12 environment for the [M1.4 comparison](experiments/m1_4_encoders/README.md#reproduce-the-comparison). The runner checks the original recording hashes and uses the published WavLM matrix. The [paired results](experiments/m1_4_encoders/trials.csv) are available without the private audio.

```sh
python -m pip install -e '.[ecapa]'
python -m kao2koe.encoders --run runs/m1.3 --out runs/m1.4
```

## Test multiple sentences and seeds

The [M1.5 protocol](experiments/m1_5_robustness/README.md#reproduction) covers batched VoxCPM2 generation on Apple silicon, both speaker encoders and Whisper transcription. The public tests recompute the ranks and transcript metrics from the published tables without downloading models or recordings.

```sh
python -m pip install -e .
python -m unittest discover -s tests
```

## Compare text inputs and select a take

The [M1.6 experiment](experiments/m1_6_pronunciation/README.md#design-and-reproducibility) compares fixed seeds, speaker ranking, three-seed selection and extra renders using alternate text. Recompute all decisions from the public transcript and score tables with the base installation.

```sh
python -m kao2koe.selection --public --out runs/m1.6-public
```

## Reproduce the M1 closeout

The [frozen M1.7 baseline](experiments/m1_7_validation/baseline.json) uses VoxCPM2 reference mode and three takes per line. Recompute the [selection decisions](experiments/m1_7_validation/choices.csv) and [nine-direction results](experiments/m1_7_validation/policies.csv) from the public score matrices and transcripts in a fresh output folder.

```sh
python -m pip install -e .
python -m kao2koe.validation --public --out runs/m1.7-public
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

**Voice consistency comes first.** The next listening study calls for 12 approved reference voices, four per language. Listeners will compare the same speaker across all nine reference and output language combinations. Native speakers will also assess pronunciation and naturalness.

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
