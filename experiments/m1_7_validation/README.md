# M1.7 · Final multilingual speech benchmark

**The three-seed selector improved the checks used to choose a take.** Across 360 new voice–script combinations, the intended voice ranked first for ECAPA in 359 cases, up from 345 with seed 42. Whisper medium matched 229 scripts, up from 193. These are selection inputs. WavLM moved from 256 to 257 and Whisper small from 154 to 179 on the same paired cases.

[Protocol](protocol.md) · [Frozen baseline](baseline.json) · [New scripts](scripts.json) · [Decisions](choices.csv) · [Reproduce](#replay-from-public-evidence)

## Did selection help on new scripts?

Each row retains one clip per case. A fixed seed needs 360 renders, and each three-take policy needs 1,080. Numbers below are counts out of **360**. The last column counts cases passing both checks kept out of selection.

| Policy | Medium matches | ECAPA first | Small matches | WavLM first | Small and WavLM |
|---|---:|---:|---:|---:|---:|
| Fixed 42 | 193 | 345 | 154 | 256 | 119 |
| Fixed 1729 | 189 | 349 | 161 | 254 | 123 |
| Fixed 2026 | 182 | 349 | 163 | 258 | 125 |
| Largest ECAPA margin | 181 | 359 | 159 | 261 | 125 |
| **Voice and wording** | 229 | 359 | 179 | 257 | 139 |

On medium, selection gained 37 matches and lost 1 relative to seed 42. On small it gained 29 and lost 4. All 1,800 policy decisions were reproduced with WavLM and small withheld. The selector chose seed 42 in 118 cases, 1729 in 116 and 2026 in 126. **132 cases still need review** because at least one primary check failed. No selected take was near-silent or reached its length cap. The noisy English window take was replaced by seed 2026, which both recognizers transcribed correctly. The Japanese clock failure also yielded to seed 2026, but its opening remained wrong.

### By output language

Each entry compares **seed 42 → three-seed selection** over 120 cases.

| Output | Medium matches | Small matches | ECAPA first | WavLM first |
|---|---:|---:|---:|---:|
| Thai | 44 → 64 | 16 → 23 | 117 → 119 | 80 → 81 |
| English | 102 → 108 | 99 → 103 | 118 → 120 | 98 → 97 |
| Japanese | 47 → 57 | 39 → 53 | 110 → 120 | 78 → 79 |

### Where spelling affects the result

The primary numbers above use M1.6 rules. The table shows selected matches under those rules and with the additional **prelisted** spelling variants. Each cell covers 120 cases. The sensitivity check leaves all choices unchanged.

| Output | Medium primary → variants | Small primary → variants | Medium error rate | Small error rate |
|---|---:|---:|---:|---:|
| Thai | 64 → 64 | 23 → 23 | 7.8% CER | 19.0% CER |
| English | 108 → 120 | 103 → 113 | 2.2% WER | 3.6% WER |
| Japanese | 57 → 72 | 53 → 65 | 14.6% CER | 19.2% CER |

Across the selected set, variant-aware agreement was **256/360** for medium and **201/360** for small. For example, medium wrote “May 5th” in all 36 raw English birthday takes while the script used “May fifth”. The primary count was 0/36, and allowing the formatting variant gave 36/36. In Japanese, 五月五日 versus 5月5日 accounted for 32 additional full matches. Neither method establishes the proportion of correctly pronounced sentences.

Eight of the 30 scripts had no primary medium matches after selection. The English and Japanese dates account for two of these and become 12/12 each under the additional rules. Thai ticket wording, the birthday and relief lines, plus Japanese names, tickets and the sound contrast still need targeted listening. For example, medium often wrote ตัว for ตั๋ว on the Thai ticket line. Verify tones with native speakers before accepting or rejecting takes on spelling alone.

## Voice identity across all nine directions

Before selection, ECAPA ranked the intended voice first on 1,043 of 1,080 takes, WavLM on 768. English references speaking Thai or Japanese accounted for 26 of the 37 ECAPA misses. The only set with no ECAPA winner was English reference `en4` reading the Thai window line. Each direction below has 120 raw takes and 40 decisions.

| Reference → output | Raw ECAPA | Selected ECAPA | Raw WavLM | Selected WavLM |
|---|---:|---:|---:|---:|
| Thai → Thai | 120/120 | 40/40 | 95/120 | 32/40 |
| Thai → English | 117/120 | 40/40 | 74/120 | 25/40 |
| Thai → Japanese | 117/120 | 40/40 | 81/120 | 29/40 |
| English → Thai | 106/120 | 39/40 | 43/120 | 14/40 |
| English → English | 119/120 | 40/40 | 110/120 | 37/40 |
| English → Japanese | 108/120 | 40/40 | 41/120 | 12/40 |
| Japanese → Thai | 116/120 | 40/40 | 103/120 | 35/40 |
| Japanese → English | 120/120 | 40/40 | 107/120 | 35/40 |
| Japanese → Japanese | 120/120 | 40/40 | 114/120 | 38/40 |

## What the measurements missed

- **A near-silent failure.** The original decoder halted on take 1,002, `ja2_th_request_2026`, at −100.31 dBFS RMS. We recorded the nonzero signal unchanged, flagged it and resumed using the same generated patches. The [baseline manifest](baseline.json) preserves both sets of module hashes. The change to quality logging did not alter generation, gain, scoring or the selection rule. Non-finite, exactly silent or malformed signals still stop the run. Normal checks remain in force for earlier experiments.
- **Two cap hits.** `th2_en_window_42` contained noisy, unintelligible speech. Both other seeds read the window line clearly. `en4_ja_clock_42` produced unrelated speech for 10.24 seconds while ECAPA still ranked the intended voice first. Duration alone is ambiguous. The English warnings `th2_en_warning_42` and `ja4_en_warning_2026` contained the words followed by a long tail.
- **The time can be right while the sentence is wrong.** Of the 36 Japanese clock takes, medium recovered the normalized substring 朝九時 29 times and the entire sentence four times. In a separate diagnostic listen to the three seeds of `th1`, `en1` and `ja1`, the hour usually sounded clear. The opening 店 often sounded like a different word or a fragment. The earlier 9時 result does not establish that a time expression will fix the rest of a line.
- **Name spelling and pronunciation diverge.** Medium gave zero full-script matches for 美咲が着いたよ。 In the same nine-take diagnostic sample the name sounded like “Misaki” in some clips, including `ja1_ja_name_2026`, transcribed as 三崎がついたよ. Others sounded different, including “meisaku” in `ja1_ja_name_42`. The fixed metric cannot distinguish all such cases. We did not change the name scoring after hearing them.

These diagnostic listens were prompted by the results. They are separate from the shuffled review below.

## Shuffled listening check

An AI assistant listened to one seed-42 versus selected pair for every language and line. All 12 voices appeared at least twice. Candidate order was randomized. The assistant knew the scripts and had seen partial aggregate results. It recorded clarity notes before revealing the seed labels. Eleven pairs replayed the same recording. Among 19 different pairs the automatic choice sounded clearer in five, seed 42 in two and 12 were tied. Ties include cases where both takes sounded wrong.

For instance, selection improved the Japanese color question for `th2`, where the baseline started with an extra vocal burst. For `en2` the Japanese ticket count was clearer in seed 42 and the ticket word sounded wrong in both. See the [full notes](listening.csv). This is a small diagnostic sample, with no native listening panel or naturalness score.

## Generation cost

The 1,080 files total **34 min 43.04 s**, ranging from 0.96 to 10.24 seconds. On an Apple M1 Pro with 32 GB memory, MLX generation took 410.8 seconds. Including overlapping CPU waveform decoding and the recovery described above, the render stage took **643.0 seconds**. That averages 0.59 s per take or 1.79 s of batch wall time per three-take case. The render real-time factor was 0.309.

The interval from starting generation to finishing the final scoring process was 1086.2 seconds. Preparation took a separate 16.5 seconds. Stages overlapped, so the [stage timings](timing.json) should not be summed. These are local throughput observations. They do not predict interactive latency. No paid inference API was used.

## M1 closeout

The frozen baseline is suitable for **research auditions with review**. Save the approved synthetic reference, reuse it directly for each language, and keep every candidate and its provenance. For comparisons, use the three fixed seeds and the unchanged selector. Preserve seed 42 as the low-cost control. Flag failed primary checks, cap hits and near-silence. Check names, numbers and cut-off endings by ear even when both recognizers agree. A different spelling or another take can help, but adaptive respelling was outside the held-out test.

| Step | Evidence carried forward |
|---|---|
| [M1.1](../m1_voice_identity/results.md) | A single saved VoxCPM2 reference can drive speech in Thai, English and Japanese. |
| [M1.2](../m1_2_similarity/README.md) | Speaker embeddings provide a repeatable voice comparison. |
| [M1.3](../m1_3_benchmark/README.md) | Twelve synthetic reference voices cover all nine language directions. |
| [M1.4](../m1_4_encoders/README.md) | ECAPA and WavLM disagree on identical waveforms. |
| [M1.5](../m1_5_robustness/README.md) | Correct voice retrieval can coincide with wrong words. |
| [M1.6](../m1_6_pronunciation/README.md) | A three-seed ranker and targeted text retries can improve wording checks on the development lines. |
| M1.7 | New scripts test the frozen ranker, separate out spelling effects and establish local generation cost. |

This closes the automated VoxCPM2 study. The [proposed human targets](../../docs/research-plan.md#planned-human-listening-study) still require independent judgments. The Confucius4-TTS comparison remains open. No image casting, adapter training or product release is part of this result.

## How to read the evidence

This is a held-out **script** test on a fixed speaker panel. We checked the 30 sentences against previous project scripts and used the original M1.3 references, four per source language. New dialogue tests generalization beyond the five lines used in M1.5 and M1.6. The same voices, the same three noise streams and the same generator recur across trials. These counts describe the panel. They cannot establish performance on new speakers or unseen characters. The prompts are new to this benchmark. Membership in VoxCPM2's pretraining data is unknown.

- [Input scripts](scripts.json) span neutral speech, questions, time, names, warnings, quantities, dates, relief, pronunciation contrasts and polite requests. Each target has ten lines, adapted for the language. We used the digit in Japanese 朝9時 and did not retry alternative spellings.
- [Frozen settings](baseline.json) pin VoxCPM2, reference hashes, source modules, checkpoints, seeds, primary rule and secondary spelling conventions. We reused the [M1.5 MLX renderer](../m1_5_robustness/README.md#backend-checks), matching its reference tensors and seeded noise byte for byte. Reference-only mode uses no transcript or image. Each of 30 GPU batches holds twelve voices and three seeds with independent stopping. The CPU codec produces untrimmed 48 kHz mono PCM24 WAVs. The patch cap is the smaller of 64 and six times the token count plus ten.
- [ECAPA](ecapa.csv) and [WavLM](wavlm.csv) each compare a complete 16 kHz resampled take to all twelve references. Rank 1 requires an outright win on six-decimal cosine scores. The margin is the intended score minus the strongest rival. These measures describe retrieval, with no absolute speaker verification threshold.
- Target-language Whisper decoding uses 0.5 s of leading silence for ASR only, no prompt, greedy decoding and an 80-token cap. The [unchanged text normalization](../../src/kao2koe/robustness_results.py) uses English words and Thai or Japanese Unicode code points, with specific spelling equivalents. Agreement is a whole-sentence check after normalization. The additional sensitivity columns allow only the listed number and orthographic substitutions. They do not enter selection. Error rates are total normalized edits divided by reference units within a language. WER and CER use different units.
- The [M1.6 selector](../../src/kao2koe/selection.py) first prefers ECAPA rank 1, then fewer medium edits, then greater ECAPA margin, then seed order 42, 1729, 2026. It chooses a clip even if none passes both primary checks. `review=1` marks those still failing ECAPA or medium. A passing flag cannot certify pronunciation or an intact ending.
- Whisper small and WavLM never choose a take. The two Whisper checkpoints share a model family and may share errors. Both spelling conventions and recognizer limitations can dominate exact matches, especially for Thai. Human identification, native-speaker pronunciation and naturalness ratings remain open.

### Data files

| File | Contents |
|---|---|
| [candidates.csv](candidates.csv) | All 1,080 take IDs, texts, raw transcripts, normalized edit distances, voice ranks, margins, durations and WAV hashes |
| [choices.csv](choices.csv) | One decision per case for each of five policies. Filter `policy=three` for the 360 selected clips |
| [policies.csv](policies.csv) | Results by policy, transfer type, voice, output, direction and line. Gains and losses compare with the same case on seed 42 |
| [raw.csv](raw.csv) | Results before selection across all seeds. Gain and loss columns are zero by construction |
| [listening.csv](listening.csv) | Playback order and AI review notes for 30 pairs. The reference script was visible and candidate identities were hidden during review |
| [timing.json](timing.json) | Observed elapsed times, batch durations, audio duration and throughput on this host |

### Replay from public evidence

Use the repository revision that published this report, Python 3.12 and a fresh output directory. The public path checks the frozen modules, recomputes transcript metrics and speaker ranks, and rebuilds all five decision policies from the published tables. It does not require GPU access or private recordings.

```sh
python -m pip install -e .
python -m kao2koe.validation --public --out runs/m1.7-public
python -m unittest discover -s tests
```

### Replay from the private archive

From the repository root, with the archive extracted under `PACK`, this additionally verifies the 12 reference files and all 1,080 recordings against both score matrices, generation metadata and both recognizers. The report output directory must be new.

```sh
python -m kao2koe.validation --baseline PACK/baseline --run PACK/m17 --out PACK/recheck
```

### Generate a fresh run

Use the [M1.5 generation environment](../m1_5_robustness/README.md#generate-and-score-locally) on Apple silicon, with the original reference bank in `runs/m1.3`, the pinned local VoxCPM2 snapshot and both multilingual OpenAI Whisper checkpoints. Start with a new `runs/m1.7` folder. Floating-point and backend changes can alter new output hashes.

```sh
python -m kao2koe.robustness prepare --holdout --run runs/m1.7
python -m kao2koe.mlx_batch --run runs/m1.7
python -m kao2koe.robustness decode --run runs/m1.7
python -m kao2koe.speech_check --run runs/m1.7 --model /path/to/medium.pt
python -m kao2koe.speech_check --run runs/m1.7 --audit --model /path/to/small.pt
python -m kao2koe.robustness wavlm --run runs/m1.7
```

Switch to the [separate ECAPA environment](../m1_4_encoders/README.md#reproduce-the-comparison) and run the final two commands. Timings are observations from the recorded run. Listening notes apply to the original waveforms.

```sh
python -m kao2koe.robustness ecapa --run runs/m1.7
python -m kao2koe.validation --out runs/m1.7/report
```
