# M2.9 · Adaptive pitch, age cues and English audio quality

**Keep the revised age prompts and compare the two selectors in listening tests.** With the original seeds, estimated age error fell for 19 of 24 characters. Adaptive selection put six more voices in range than standard selection, at a small cost in estimated age accuracy. The English recordings show a possible loss of high frequencies in some takes. We still need listeners to identify which side sounds worse and how.

[Aggregate data](comparison.json) · [Pitch and prompt rules](../../src/kao2koe/adaptive.py) · [Paired evaluation](../../src/kao2koe/adaptive_results.py) · [English diagnostics](../../src/kao2koe/audio_audit.py) · [Private player builder](build_review.py) · [Tests](../../tests/test_adaptive.py)

## Paired results

The baseline is the exact [M2.8 selected set](../m2_8_casting/README.md) heard in the last review. The earlier report also listed a standard set with 16.85 years of error. That set was never the M2.8 side of the listening pairs.

We kept all 24 synthetic characters, 12 anime and 12 realistic. Each has three casting slots and one script in its assigned language. We rendered three VoxCPM2 takes per slot, 216 in total. Each column covers 72 slots. The three new columns draw from the same run.

| Measure | Reviewed M2.8 | M2.9 same seed | M2.9 standard | M2.9 adaptive |
|---|---:|---:|---:|---:|
| Mean absolute age error, years ↓ | 17.81 | 13.77 | **12.77** | 13.26 |
| Age band matched | 29 | 34 | **37** | 34 |
| Characters with age and presentation matched in one take | 11 | 13 | 13 | 12 |
| Median pitch within adaptive range | 44 | 46 | 43 | **49** |
| Above / below / uncertain pitch | 17 / 6 / 5 | 17 / 4 / 5 | 18 / 4 / 7 | 13 / 3 / 7 |
| All three in range, out of 24 characters | 6 | 7 | 4 | 7 |
| Requested tempo matched | 45 | 40 | 34 | 37 |
| Presentation aligned / possible mismatch / uncertain | 43 / 3 / 26 | 44 / 0 / 28 | 39 / 4 / 29 | 39 / 3 / 30 |
| Characters with a presentation match | 21 | 23 | 23 | 22 |
| Mean within-trio WavLM cosine ↓ | 0.793 | 0.834 | 0.768 | 0.790 |
| Mean within-trio ECAPA cosine ↓ | 0.242 | 0.357 | 0.273 | 0.287 |
| Whisper medium / small exact transcripts | 58 / 46 | 53 / 46 | 58 / 46 | 58 / 46 |
| Technical flags | 0 | 0 | 0 | 0 |
| English takes below the exploratory high-frequency threshold, out of 24 | 7 | 3 | 5 | 4 |

**Same seed** changes the prompt while retaining the seed used for each reviewed M2.8 recording. **Standard** uses the original quality and diversity rules. **Adaptive** adds the new pitch, English spectrum and tempo priorities. Adaptive changed 11 of the standard choices. Both selectors retained the previous seed in 32 slots. One raw take triggered a technical flag.

### What the differences mean

- **Age improved most consistently.** The same-seed change was −4.04 years (95% interval −7.22 to −0.39). With adaptive selection the change was −4.55 years (−7.24 to −1.85), with 19 characters improving and five worsening. Standard selection improved 21 characters. For the 15 previously age-tagged slots, adaptive error fell from 21.77 to 16.58 years, yet age-band matches slipped from five to four.
- **Older voices remain difficult.** Under-40 matches rose from 13 to 21 of 24. Ages 40–59 fell from 13 to 10. For ages 60+, mean error fell from 26.57 to 20.66 years, but just three of 24 reached 60 in either reviewed set. These are estimates from a frozen speech model. Perceived age still needs listening.
- **Pitch improved unevenly.** Eight characters gained in-range takes, six lost them and ten stayed level. The change was +6.9 percentage points (−8.3 to +23.6). Among six pitch complaints the count went from one to three. The former high slots went from nine to 16 of 24. Prior listening choices helped define these windows, and selection directly favors them. This is a development measure with no independent evidence yet of perceived pitch fit.
- **Tradeoffs matter.** Tempo matches fell by eight. WavLM similarity changed by −0.003 (−0.054 to +0.049) and ECAPA by +0.045 (−0.008 to +0.096). The encoders give no clear evidence for better variety. In the 31 formerly rejected pairs, estimated age error fell from 18.15 to 13.20 years. Only a new review can establish whether rejections fell.

Intervals use the 2.5th and 97.5th percentiles of 20,000 paired bootstrap draws over whole characters, keeping all three slots together. These intervals describe variation across this development panel. They exclude variation from new listeners, new scripts or fitting the rules on other data.

| Reviewed M2.8 → adaptive M2.9 | Age error, years | In range | Presentation aligned | Medium / small exact in M2.9 |
|---|---:|---:|---:|---:|
| Thai | 16.94 → 12.51 | 17 → 19 | 16 → 13 | 10 / 0 |
| English | 17.43 → 11.11 | 12 → 15 | 7 → 10 | 24 / 24 |
| Japanese | 19.06 → 16.17 | 15 → 15 | 20 → 16 | 24 / 22 |

Each language covers eight characters and 24 clips. Character and script differences limit cross-language comparisons. Both transcript counts stayed constant in each language. Thai still needs human pronunciation review. Age error fell from 17.82 to 13.73 for anime and from 17.80 to 12.79 for realistic characters.

## What the English review can tell us

Eight of nine audio-quality tags were on English pairs across five characters. The old form tagged the whole pair. It never asked which version had the problem or whether the listener heard muffling, noise, distortion or something else. The other 16 English pairs had no audio tag and may still contain defects.

We checked all 48 English WAV masters from M2.7 and M2.8 against the MP3s embedded in the actual M2.8 player. Both Whisper models matched every transcript. No master hit 0.9999 full scale or ended with the last 20 ms above −15 dB relative to overall power. No decoded MP3 reached 0 dBFS sample peak. After aligning delay and fitting gain, the median signal-to-residual ratio for tagged M2.8 previews was 37.82 dB versus 34.88 dB for the others. Higher means closer to the master. These checks found little support for clipping or systematically worse MP3 fidelity as the explanation. They cannot rule out audible artifacts.

**The strongest clue was in the masters.** We measured the fraction of total power at or above 8 kHz with a 2,048-sample Welch spectrum at 48 kHz. Lower values mean less upper-frequency energy. We chose −32 dB after seeing the review data as an exploratory screening threshold.

| English set | Median dB, tagged slots | Median dB, other slots | Below threshold, tagged / other |
|---|---:|---:|---:|
| M2.7 | −23.25 | −23.04 | 1/8 · 0/16 |
| M2.8 | −34.70 | −24.34 | 5/8 · 2/16 |
| M2.9 same seed | −26.43 | −24.41 | 2/8 · 1/16 |
| M2.9 standard | −30.66 | −25.28 | 3/8 · 2/16 |
| M2.9 adaptive without spectrum priority | −30.66 | −24.81 | 3/8 · 2/16 |
| M2.9 adaptive | −30.66 | −24.81 | 3/8 · 1/16 |

The M2.8 difference was 10.36 dB above 8 kHz, versus less than 1 dB in the 4–8 kHz band. Comparing tagged and other slots within each of the five affected characters gave a mean gap of −9.04 dB in M2.8 and −8.61 dB in M2.9 adaptive. The gap persisted. A different voice or articulation can change this measure naturally.

Removing the spectrum priority changed two choices. Giving it priority removed one low-energy take outside the tagged group and left the tagged count unchanged. **The rule alone does little for the reported issues.** Use it as a review cue until independent listening confirms its value. The new player uses uncompressed previews for both versions and records the affected side and audible symptom.

## How feedback changes generation

The M2.8 export contained 72 overall choices made with hidden labels and no prior reveal recorded for the card. M2.8 won 15, M2.7 won 10, 16 tied and 31 chose neither. The reviewer also supplied 61 age judgments. We verified all 144 master hashes. Free text stays out of generation. No model was trained.

1. **Set pitch ranges.** Start from the median reliable pitch of presentation-aligned synthetic M2.8 voices in each provisional target group. These are local anchors for written casting briefs. Keep reliable pitches from preferred takes, include both for ties and exclude possible presentation mismatches. Pitch complaints and rejected pairs supply no anchor.
2. **Combine preferences.** Clamp each median shift from its group anchor to ±4 semitones. Shrink the character shift by multiplying by 0.6. With a slot preference, use 65% slot shift and 35% shrunk character shift. For a rejection or pitch complaint, use the character shift and lower a former high slot by one semitone. Otherwise fall back to offsets of −2, 0 and +1. Clamp the result again to ±4, then allow ±4 semitones around that center. Two pYIN estimates must agree within one semitone to score pitch. Uncertain clips stay in the denominator.
3. **Prompt VoxCPM2.** Give a qualitative cue below −1, within ±1 or above +1 semitone. The run used 26 lower, 29 conversational and 17 lifted cues. Numeric windows guide selection. Keep the acting role and tempo, add exact age and age-specific resonance or articulation, and emphasize delivery for age complaints, rejected age pairs or an M2.7 age win. English prompts request clear studio speech. Quality-tagged prompts emphasize voicing and consonants.
4. **Select a trio.** Enumerate 27 combinations per character. Minimize technical flags, Whisper medium edits and the number of ECAPA pairs at or above 0.75, in that order. Keep the worst pair cosine within 0.08 of the best remaining maximum. Prefer fewer low-energy English takes, then more pitch matches, more tempo matches, lower maximum similarity and earlier takes. Retain the earlier tempo references and [presentation checks](../m2_6_compatibility/README.md). WavLM, Whisper small and the age model are evaluation-only.

## Reproduce the private run

Use the Python 3.12 environments, original private files, pinned checkpoints and offline Apple silicon setup from [M2.7](../m2_7_presentation/README.md#run-locally). Install the similarity, apple, portraits, voxcpm and casting extras in the primary environment. Install ECAPA and portraits in the separate environment referenced by `ECAPA_PYTHON`. Keep the frozen M1.3 grid and the M2.5–M2.8 runs intact.

The age model is an optional external research dependency under [CC BY-NC-SA 4.0](https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender/blob/bad2737f529168bc3d3fcd97edfaba9583c7d36d/LICENSE). The complete comparison below requires access appropriate for that model. Put its pinned `config.json`, `preprocessor_config.json` and `model.safetensors` together in a private checkpoint folder. The age evaluator verifies their hashes and runs locally. It also accepts the same weight bytes via standard input with `--stream`. No weights or model code are distributed.

FFmpeg decodes the old embedded MP3s and measures preview levels. Keep the original offline M2.8 HTML and its JSON review export. Use a new private `runs/m2.9` directory and an unchanged copy of M2.8's `descriptions.json`. Start with a fresh [M2.5](../m2_5_auditions/README.md) audition review in that directory. Include the verified character grants, dates, presentation targets, reviewer, evidence and scope `private_local_adaptive_auditions`. With permission for those inputs and this evaluation, add the following fields from the repository root.

```python
from pathlib import Path
from kao2koe import adaptive, compatibility
from kao2koe.pilot import digest
from kao2koe.similarity import read_json

root = Path("runs")
prior = root / "m2.8"
export = Path("/private/path/to/M2.8-review.json")
path = root / "m2.9/audition-review.json"
review = read_json(path)
review["adaptive"] = adaptive.bind(root, export)
review["review_sha256"] = digest(export)
review["baseline"] = {f: digest(prior / f) for f in
                      ("comparison.json", "paired-private.json", "jobs.json", "candidates.json")}
compatibility.write(path, review)
```

Run the following stages sequentially to minimize memory use. The ordinary selector's `candidates.json` is the **standard** comparison. The **selected** M2.9 shortlist is in `paired-private.json` after the report step.

```sh
umask 077
R=runs/m2.9
python -m kao2koe.auditions prepare --root "$R"
python -m kao2koe.adaptive_results validate
python -m kao2koe.audio_audit /private/path/to/Kao2Koe-M2.8.html
python -m kao2koe.audition_mlx --root "$R"
python -m kao2koe.auditions decode --root "$R"
"$ECAPA_PYTHON" -m kao2koe.auditions ecapa --root "$R" --checkpoint /path/to/embedding_model.ckpt
python -m kao2koe.auditions medium --root "$R" --checkpoint /path/to/medium.pt
python -m kao2koe.auditions select --root "$R"
python -m kao2koe.auditions small --root "$R" --checkpoint /path/to/small.pt
python -m kao2koe.auditions audit --root "$R"
python -m kao2koe.age_screen --adaptive --checkpoint /path/to/age-model
python -m kao2koe.adaptive_results pitch
"$ECAPA_PYTHON" -m kao2koe.adaptive_results ecapa --checkpoint /path/to/embedding_model.ckpt
python -m kao2koe.adaptive_results wavlm --checkpoint /path/to/wavlm
python -m kao2koe.adaptive_results report
python experiments/m2_9_adaptive/build_review.py --archive
```

The private player uses 48 kHz, 16-bit PCM previews with matched levels. Each character keeps a consistent left/right assignment across A, B and C. Each version comes first for 12 characters. Rate the pairs before revealing versions. Record pitch fit, affected side and sound quality separately. Export the review to preserve it. The CSV files include the matched slots, a character summary for all four arms and English diagnostics for M2.7 through M2.9. The two archives keep the original levels of the standard and adaptive WAVs.

The owner authorized one local development run with aggregate reporting. Only the software, method and aggregate findings are public. Keep portraits, prompts, review exports, model files, audio, derived records and the populated player private. The public template contains no pilot media.
