# M2.7 · Does an explicit voice cue improve casting?

**22 of 24 characters had at least one presentation-aligned audition, up from 17 in M2.6.** Adding one sentence to the VoxCPM2 design prompt reduced possible gender mismatches from 20 to 2 across 72 selected recordings. The same improvement in flag count appeared when we held the exact seed fixed. The biggest unresolved question is whether the three voices still sound different enough to offer useful choices.

[Aggregate results](comparison.json) · [Prompt planner](../../src/kao2koe/auditions.py) · [Paired analysis](../../src/kao2koe/presentation.py) · [Tests](../../tests/test_presentation.py) · [M2.6 baseline](../m2_6_compatibility/README.md)

[M2.8 follow-up](../m2_8_casting/README.md) uses a private review of these pairs to test age cues, acting directions and a second selection rule.

## Main comparison

Each column covers the same 24 characters, with three directions per character. The last column uses the ordinary take selector, which chose the same seed as M2.6 in 29 of 72 slots. The middle column uses the original seed in all 72.

| Automated check | M2.6 | M2.7 fixed seed | M2.7 selected |
|---|---:|---:|---:|
| Presentation aligned | 24/72 | 44/72 | **45/72** |
| Possible mismatch | 20/72 | 2/72 | **2/72** |
| Uncertain | 28/72 | 26/72 | **25/72** |
| At least one aligned candidate | 17/24 | 22/24 | **22/24** |
| First-ranked direction aligned | 7/24 | 17/24 | **17/24** |
| At least one aligned in both presentation and relative register | 9/24 | 13/24 | **11/24** |
| All three pitch registers in the requested order | 9/24 | 8/24 | **6/24** |

**How the same 72 directions changed** after normal take selection is shown below. Ten formerly flagged slots became uncertain. One previously uncertain slot was newly flagged. The two remaining flags were in one Japanese trio, which also had an aligned option. Both trios without an aligned option were entirely uncertain.

| M2.6 → M2.7 | Aligned | Possible mismatch | Uncertain |
|---|---:|---:|---:|
| Aligned | 19 | 0 | 5 |
| Possible mismatch | 9 | 1 | 10 |
| Uncertain | 17 | 1 | 10 |

Six characters gained a matching option and one lost it. The paired change in character coverage was +20.8 percentage points (95% bootstrap interval 0.0 to +41.7). The fraction of aligned clips rose by 29.2 points (+16.7 to +41.7), while the fraction flagged fell by 25.0 points (−34.7 to −15.3). These intervals describe variation across these characters. They do not account for systematic errors in the encoders.

## Where the effect appeared

All figures below compare M2.6 with M2.7 **selected**. The first three columns count clips. The last counts characters. Each language covers 24 recordings and eight characters. Each visual domain and each provisional target covers 36 recordings and 12 characters.

| Group | Aligned | Possible mismatch | Uncertain | At least one aligned |
|---|---:|---:|---:|---:|
| Thai | 10 → 19 | 5 → 0 | 9 → 5 | 5 → 8 |
| English | 6 → 13 | 6 → 0 | 12 → 11 | 6 → 7 |
| Japanese | 8 → 13 | 9 → 2 | 7 → 9 | 6 → 7 |
| Anime | 12 → 20 | 8 → 2 | 16 → 14 | 9 → 11 |
| Realistic | 12 → 25 | 12 → 0 | 12 → 11 | 8 → 11 |
| Feminine target | 11 → 26 | 9 → 0 | 16 → 10 | 9 → 12 |
| Masculine target | 13 → 19 | 11 → 2 | 12 → 15 | 8 → 10 |

## What we would keep and what needs work

- **Keep the optional creator cue.** The fixed-seed result supports an effect from changing the prompt. The screen alone cannot establish whether creators prefer the new voices. Keep open casting available and keep the 25 uncertain clips in the review.
- **Test variety next.** Across 72 within-trio pairs, the median ECAPA cosine rose from 0.133 to 0.363. The median rose within 19 of 24 trios. No pair reached the exploratory 0.75 review threshold. The high-register median (200.7 Hz) was slightly below the middle-register median (206.0 Hz). Only six trios were confidently ordered low, middle, high. Compare stronger register and timbre directions with the present cues, then ask listeners about fit and distinctness independently.
- **Check the spoken lines separately.** No new raw take triggered a technical flag. Whisper medium exact transcript matches rose from 56 to 62 and held-out small matches from 46 to 47. All 24 Thai clips still disagreed with small, compared with 10 disagreements on medium. This is a wording-review signal on one sentence, with no verified pronunciation error count.

## How we compared the prompts

The same 12 realistic and 12 anime portraits each retained their assigned audition language, one line, three ranked image-derived directions and three seeds per direction. We used the written character briefs as provisional targets with the owner's approval. The prompt change was a single English sentence inside the voice-design parentheses, before the existing direction. The new sentence is never appended to the spoken script.

| Setting | Added text |
|---|---|
| F | `An adult woman.` |
| M | `An adult man.` |
| open | No addition |

The two explicit settings are prompt controls. The renderer does not infer identity from appearance. The paired experiment used the original 12 F and 12 M targets. Open casting preserves the [M2.5](../m2_5_auditions/README.md) prompt. Other roles and nonbinary presentations have not been evaluated.

We reused the pinned VoxCPM2 snapshot, MLX generation with 10 steps, CFG 2.0 and a 64-patch limit, followed by the CPU decoder at 48 kHz. The comparison validates all 216 jobs against M2.5 before scoring. Three groups of 72 slots share the original character and direction, including the private A/B/C order.

- **M2.6 baseline** replays the selected M2.5 masters. We reproduced every private M2.6 score before comparing arms.
- **M2.7 fixed seed** uses the new take with the exact seed selected in M2.6 for each direction. This isolates the prompt change on a subset previously selected for the baseline.
- **M2.7 selected** repeats the same selector on the new 216 takes. It minimizes technical flags, Whisper medium edits, pairs with ECAPA cosine ≥ 0.75, maximum pair cosine, then take numbers. Neither presentation scores nor Whisper small enter selection.

The [M2.6 screen](../m2_6_compatibility/README.md#how-reliable-are-the-flags) compares speaker embeddings with two groups of synthetic M1.3 voices reading the same line. All eight signs from two encoders and four comparison pools must agree. Uncertain clips remain in every denominator. In the control check, 26 of 36 readings aligned with the original prompt, five disagreed and five were uncertain. These models can respond to pitch, timbre and accent. ECAPA also contributes to selection. A flag cannot establish perceived gender or a listener's casting choice.

The same pYIN register check compares each candidate with the other voices in its own trio. The pace comparison uses each arm's language median. Intervals use the 2.5th and 97.5th percentiles of 20,000 paired bootstrap draws of 24 characters with replacement, seed 2700. Each draw keeps all three directions together. Small subgroups, a single line per language, correlated comparisons and a noisy proxy limit interpretation. There are no listener scores or new multilingual identity tests in this run.

## Run locally

Only code and aggregate findings are public. The owner verified this private run separately, including the original materials, new auditions, evaluation and private playback. No training, external processing, third-party listener study or public sample release is covered. Keep all other files private under the [data policy](../../docs/data-policy.md).

Use Python 3.12, the [M2.5 synthesis dependencies](../m2_5_auditions/README.md#reproduce-on-approved-local-material), [M2.6 analysis environments](../m2_6_compatibility/README.md#reproduction), and locally cached checkpoints. The ECAPA environment also needs the portraits extra. Set `ECAPA_PYTHON` to its interpreter path. Run from the repository root in the synthesis environment with the similarity and casting extras installed.

1. Retain the original private grid, M2.5 inputs and M2.6 caches. After checking permissions, copy the frozen M2.5 `descriptions.json` into a fresh `runs/m2.7` folder. Create a new `audition-review.json` in the M2.5 format. Supply a top-level `presentation` map with one F, M or open setting per character. An omitted map runs the old prompt planner.
2. For the paired analysis, also set the review's `scope` to `private_local_paired_auditions`, record `reviewer` and `evidence`, link `parent` to the M2.6 verification ID, and map the names `verification.json`, `private.json`, `summary.json` to their M2.6 SHA-256 values under `baseline`. Supply the same targets as M2.6. Custom targets are supported in generation and excluded from this fixed comparison.
3. Run the following stages sequentially. The paired analysis CLI expects the original run folders under `runs/`.

```sh
R=runs/m2.7
python -m kao2koe.auditions prepare --root "$R"
python -m kao2koe.presentation validate
python -m kao2koe.audition_mlx --root "$R"
python -m kao2koe.auditions decode --root "$R"
"$ECAPA_PYTHON" -m kao2koe.auditions ecapa --root "$R" --checkpoint /path/to/embedding_model.ckpt
python -m kao2koe.auditions medium --root "$R" --checkpoint /path/to/medium.pt
python -m kao2koe.auditions select --root "$R"
python -m kao2koe.auditions small --root "$R" --checkpoint /path/to/small.pt
python -m kao2koe.auditions audit --root "$R"
"$ECAPA_PYTHON" -m kao2koe.presentation ecapa --checkpoint /path/to/embedding_model.ckpt
python -m kao2koe.presentation wavlm --checkpoint /path/to/wavlm
python -m kao2koe.presentation pitch
python -m kao2koe.presentation report
```

Review `comparison.json` before any aggregate publication. For private use, run `python experiments/m2_7_presentation/build_review.py --archive` with FFmpeg installed. This creates the comparison HTML, private CSV and an optional ZIP of 72 new masters. Audio levels are matched within each pair for MP3 playback. WAVs retain their original levels. The player hides version labels by default and balances their order across the 72 pairs. Ratings and notes stay local. Export them before closing. The publicly available unit tests exercise pairing and aggregate consistency without accessing private media.
