# M2.8 · Can listening feedback improve the next auditions?

**Keep the new prompt design with the standard selector as the next baseline.** Across 24 synthetic characters, that combination reduced the age model's mean absolute error from 20.94 to 16.85 years. It also reduced average within-trio similarity on both speaker encoders compared with M2.7. The experimental selector gave more control over pitch and timing at the cost of some age and presentation matches. We kept its selections as the planned blind comparison against M2.7 so the listener can judge that tradeoff.

[Aggregate results](comparison.json) · [Prompt policy](../../src/kao2koe/casting.py) · [Selector and evaluation](../../src/kao2koe/feedback.py) · [Age measurement](../../src/kao2koe/age_screen.py) · [Private player builder](build_review.py) · [Tests](../../tests/test_casting.py)

## Results on the same 24 characters

We generated 216 new VoxCPM2 takes. Each column below covers the same 72 slots. The three M2.8 columns reuse takes from one run. They are not independent replications. **Personality fit and listener preference for M2.8 remain unmeasured.** The prior review shaped the prompts, and its ratings belong to the earlier comparison.

| Measure | M2.7 | M2.8 fixed seed | M2.8 standard | M2.8 selected |
|---|---:|---:|---:|---:|
| Mean absolute age error in years ↓ | 20.94 | 18.21 | **16.85** | 17.81 |
| Estimated age band aligned | 24/72 | 30/72 | **31/72** | 29/72 |
| Characters with age band and presentation aligned in one voice | 9/24 | 12/24 | **14/24** | 11/24 |
| Requested delivery tempo matched | 29/72 | 38/72 | 38/72 | **45/72** |
| Correctly ordered pitch trios | 6/24 | 7/24 | 4/24 | **8/24** |
| Mean within-trio WavLM cosine ↓ | 0.808 | 0.779 | 0.783 | 0.793 |
| Mean within-trio ECAPA cosine ↓ | 0.329 | 0.292 | 0.230 | 0.242 |
| Aligned / possible mismatch / uncertain presentation | 45 / 2 / 25 | 46 / 2 / 24 | 46 / 2 / 24 | 43 / 3 / 26 |
| Characters with a presentation match | 22/24 | 22/24 | 23/24 | 21/24 |
| Whisper medium / small transcript matches | 62 / 47 | 50 / 42 | 58 / 46 | 58 / 46 |
| Technical flags | 0 | 2 | 0 | 0 |

The new selector changed 18 of the standard selector's 72 choices. It improved pitch ordering in aggregate but **did not improve speaker separation over standard selection**. Both selectors kept the original M2.7 seed for 27 of 72 slots. Three of the 216 raw takes triggered technical flags. Neither shortlist retained any.

### What improved, and where the system struggled

- **Age.** With standard selection, error fell for 18 characters and rose for six. The paired mean change was −4.09 years (95% bootstrap interval −8.09 to −0.17). With experimental selection the change was −3.13 years (−6.81 to +0.61). For the 24 older-role slots, only four standard and three experimental estimates reached age 60, up from zero. The experimental set's error for roles under 40 increased from 12.01 to 14.66 years. Simply asking for an age does not reliably convey it.
- **Prior rejections.** In the 27 slots where the reviewer previously chose neither version, the experimental set matched the new pace target in 17, up from seven, while age-band matches increased from seven to eight. Among the 32 previous M2.7 wins, presentation matches fell from 18 to 15. Keep the previous takes available. A fresh listening comparison is needed to learn whether rejection rates fell.
- **Variety.** With experimental selection, ECAPA similarity fell for 20 characters, with a mean change of −0.087 (−0.122 to −0.048). Held-out WavLM similarity fell for 15, with a mean change of −0.015 (−0.059 to +0.033). The independent check leaves room for no improvement. The standard selector also had a WavLM interval spanning zero.
- **Wording.** The experimental set had four fewer medium matches and one fewer small match than M2.7. Small again disagreed on all 24 Thai recordings. Keep pronunciation review separate from character fit.

### Language breakdown

Each row compares M2.7 → M2.8 experimental selections on eight characters and 24 clips.

| Language | Age error in years ↓ | Tempo matches | Ordered trios | WavLM cosine ↓ | Presentation matches |
|---|---:|---:|---:|---:|---:|
| Thai | 19.93 → 16.94 | 11 → 14 | 2 → 0 | 0.886 → 0.830 | 19 → 16 |
| English | 18.54 → 17.43 | 11 → 17 | 2 → 6 | 0.735 → 0.719 | 13 → 7 |
| Japanese | 24.34 → 19.06 | 7 → 14 | 2 → 2 | 0.803 → 0.830 | 13 → 20 |

The domain results also differ. Mean age error fell from 19.73 to 17.82 years for anime and from 22.15 to 17.80 for realistic portraits. WavLM similarity fell for anime but rose slightly for realistic portraits. Each character speaks only one language here. Language comparisons therefore also reflect the assigned characters and scripts.

## How the review changed the prompts

The owner authorized this private local development run and aggregate reporting. We verified the 24 cards and all 144 version-specific WAV hashes against the [M2.7](../m2_7_presentation/README.md) review. The export recorded all 72 choices with labels hidden at the time of selection. It cannot tell us whether the reviewer had previously seen the labels. We used only the fixed choices. The review provided no rejection reasons or personality labels.

| Prior choice | Slots | M2.8 policy |
|---|---:|---|
| M2.7 | 32 | Keep the previous voice description and lead with a personality cue |
| Tie | 9 | Preserve the description and add a personality cue at the end |
| M2.6 | 4 | Try a more restrained conversational delivery in the same register |
| Neither | 27 | Replace the delivery with a contrasting interpretation for that register |

Every new prompt retains the adult presentation cue and adds the exact written age and a broad age description. We used under 40, 40–59 and 60+ as working groups for these adult briefs. Age and presentation come from the written brief. We chose acting directions such as *patient and reassuring* or *playfully skeptical* from the original casting direction. For rejected pairs the low, middle and high alternatives emphasize quiet confidence, sincerity and good humor respectively. These are hypotheses to audition. One listener's preference between two clips cannot identify which trait caused the choice.

We changed voice design only. No model was fine-tuned or trained on the feedback. The 24 characters, 12 per visual style, each retain one assigned language, three casting slots, the original script and three identical seed values per slot. A/B/C identifies the corresponding slot even when the delivery has changed. We reused the M2.7 VoxCPM2 checkpoint, sampling settings, MLX generation and 48 kHz decoder. These characters informed the changes and are development examples, so the comparison does not establish generalization.

## Four comparisons

- **Baseline** replays the 72 M2.7 selections.
- **Fixed seed** pairs each baseline choice with its M2.8 generation at the same seed.
- **Standard** runs the original selector on the new takes. This captures the combined prompt changes under the previous policy.
- **Selected** applies the new variety and timing rules to those same takes. This is the M2.8 listening set.

For each character we evaluated all 27 possible trios. We retained the best technical-flag count, Whisper medium edit count and number of ECAPA pairs at or above 0.75, in that order. We allowed a maximum pairwise cosine at most 0.08 above the best remaining maximum. Within that range we favored more adjacent register gaps in the requested order of at least one semitone, then more matching delivery tempos, then a lower worst cosine, then take number. These thresholds are exploratory. The eligibility checks allow a direct test of what happens when pitch and timing receive priority over minimizing speaker similarity alone.

## What the measurements mean

- **Age** uses the frozen [audEERING wav2vec 2.0 model](https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender/tree/bad2737f529168bc3d3fcd97edfaba9583c7d36d) for a local noncommercial research comparison. We resampled each 48 kHz WAV to 16 kHz, normalized it, averaged the final hidden states over time and applied only the age regression head. We multiplied the output by 100 and compared it with the written age. The mean absolute difference in years and the broad age-group match rate are model-based proxies. An estimate can be biased by language, duration, style or synthetic speech. No age estimate enters selection.
- **Delivery** checks duration against the original M2.7 language median on the same sentence. For each slot we applied the intended M2.8 pace to both versions. Slow and quick require over 5% more or less time respectively. Steady accepts a difference of at most 10%. Pauses count. This metric is a selection input and says little about perceived personality on its own.
- **Register** retains the [M2.6 pYIN reliability and ordering rules](../m2_6_compatibility/README.md#did-the-recordings-follow-the-written-directions). A trio counts only if all three pitches are reliably ordered. The half-semitone evaluation margin differs from the one-semitone selection preference.
- **Diversity** uses the mean cosine of the three speaker pairs within each character, averaged over characters. Lower means less similar embeddings. ECAPA contributes to selection. WavLM is held out from selection. These means differ from the pooled medians in the M2.7 report. A lower cosine need not imply three distinct, castable voices.
- **Presentation and speech** reuse the [M2.6 stability screen](../m2_6_compatibility/README.md#how-reliable-are-the-flags) and the two M2.7 Whisper checks. Presentation flags describe similarity to groups of prompted synthetic voices. Whisper small stays outside selection. Transcript disagreements alone do not establish pronunciation errors.

The paired intervals use 20,000 bootstrap draws of 24 characters with replacement, seed 2800. Each draw retains all three directions and both versions of the character. The reported bounds are the 2.5th and 97.5th percentiles. In the JSON, changes in binary metrics are proportions. Intervals reflect variation in this small development set and exclude systematic model error. Neither the prior feedback nor the acoustic measurements are listener ratings of the new voices.

## Reproducing the comparison

Use the Python 3.12 environments, original private files, pinned checkpoints and offline Apple silicon setup from [M2.7](../m2_7_presentation/README.md#run-locally). Install the similarity, apple, portraits, voxcpm and casting extras in the primary environment. Install ECAPA and portraits in the separate environment referenced by `ECAPA_PYTHON`. Keep the frozen M1.3 grid and the M2.5–M2.7 runs intact.

The age model is an optional external research dependency under [CC BY-NC-SA 4.0](https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender/blob/bad2737f529168bc3d3fcd97edfaba9583c7d36d/LICENSE). The complete comparison below requires access appropriate for that model. Put its pinned `config.json`, `preprocessor_config.json` and `model.safetensors` together in a private checkpoint folder. The age evaluator verifies their hashes and runs locally. It also accepts the same weight bytes via standard input with `--stream`. No weights or model code are distributed.

Create a fresh private `runs/m2.8` folder. Copy the frozen M2.7 `descriptions.json` there. Prepare a fresh M2.5-format audition review with verified rights, expiry, M2.7 presentation targets, reviewer, evidence and scope `private_local_feedback_auditions`. Confirm authorization for the prior auditions, written briefs, review responses, playback and this specific evaluation before using any private material. Only a complete review with hidden-label choices is accepted. The following snippet adds the derived directions to that new review from the repository root.

```python
from pathlib import Path
from kao2koe import casting, compatibility
from kao2koe.pilot import digest
from kao2koe.similarity import read_json

root = Path("runs")
prior = root / "m2.7"
export = Path("/private/path/to/M2.7-review.json")
path = root / "m2.8/audition-review.json"
review = read_json(path)
review["casting"] = casting.bind(root, export)
review["review_sha256"] = digest(export)
review["baseline"] = {f: digest(prior / f) for f in
                      ("comparison.json", "paired-private.json", "jobs.json", "candidates.json")}
compatibility.write(path, review)
```

Run the following stages sequentially to minimize memory use. The ordinary selector's `candidates.json` is the **standard** comparison. The **selected** M2.8 shortlist is in `paired-private.json` after the report step.

```sh
R=runs/m2.8
python -m kao2koe.auditions prepare --root "$R"
python -m kao2koe.feedback validate
python -m kao2koe.audition_mlx --root "$R"
python -m kao2koe.auditions decode --root "$R"
"$ECAPA_PYTHON" -m kao2koe.auditions ecapa --root "$R" --checkpoint /path/to/embedding_model.ckpt
python -m kao2koe.auditions medium --root "$R" --checkpoint /path/to/medium.pt
python -m kao2koe.auditions select --root "$R"
python -m kao2koe.auditions small --root "$R" --checkpoint /path/to/small.pt
python -m kao2koe.auditions audit --root "$R"
python -m kao2koe.age_screen --checkpoint /path/to/age-model
python -m kao2koe.feedback pitch
"$ECAPA_PYTHON" -m kao2koe.feedback ecapa --checkpoint /path/to/embedding_model.ckpt
python -m kao2koe.feedback wavlm --checkpoint /path/to/wavlm
python -m kao2koe.feedback report
python experiments/m2_8_casting/build_review.py --archive
```

The optional final step requires FFmpeg. The private player keeps the two versions on consistent sides across a trio, with 12 characters per side assignment. It matches preview levels within each pair. The WAV archives preserve the original levels for both the experimental and standard selections. The private character CSV includes all four comparisons. Reviewers can rate overall casting, apparent age, personality and trio variety separately and flag issues. Show the model checks after listening. Export JSON to preserve the decisions. All recordings, portraits, prompts, ratings and per-character results remain private. Check authorization and disclosure risk before publishing even the aggregate `comparison.json`.
