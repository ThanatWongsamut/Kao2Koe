# M1.6 · Which take should Kao2Koe keep?

**Select among three seeds first.** This improved wording matches on both recognizers across the original 180 voice–language–sentence sets. Japanese meeting time was the strongest case for changing the text itself. Use 9時 for that prompt. The Thai results need a native listening check before changing the default spelling.

[Protocol](protocol.md) · [Inputs](scripts.json) · [All decisions](choices.csv) · [Paired results](representations.csv) · [Reproduction](#design-and-reproducibility)

## What did seed selection buy?

For each voice and script, first favor candidates ranked first by ECAPA-TDNN among all 12 references. Then prefer fewer normalized edits in the Whisper medium transcript, then a larger ECAPA margin. Every take competes against the original intended text. We measured Whisper small and WavLM separately and kept both out of the decision.

| Policy on original inputs | Renders | Medium matches | Small matches | ECAPA first | WavLM first |
|---|---:|---:|---:|---:|---:|
| Seed 42 | 180 | 133 | 115 | 177 | 134 |
| Seed 1729 | 180 | 148 | 117 | 176 | 130 |
| Seed 2026 | 180 | 144 | 114 | 178 | 138 |
| Largest ECAPA margin of three | 540 | 146 | 117 | 180 | 139 |
| Voice and wording, three seeds | 540 | **165** | **129** | **180** | 134 |

Each row returns 180 clips. On medium, the three-seed rule matched **91.7%**, up from 73.9% on seed 42 and 82.2% on the strongest fixed seed, 1729. Medium helps choose the winner, so its score is optimistic. On small, selection gained 19 matches and lost five against seed 42, rising from **63.9% to 71.7%**. WavLM remained at 134/180. The number passing both small and WavLM rose from 93 to 102.

| Output | Medium, 42 → three | Small, 42 → three | WavLM, 42 → three |
|---|---:|---:|---:|
| Thai | 33 → 49 | 17 → 18 | 39 → 37 |
| English | 57 → 59 | 59 → 60 | 51 → 53 |
| Japanese | 43 → 57 | 39 → 51 | 44 → 44 |

Each language has 60 sets. Japanese accounted for 12 of the 14 net gains on small. Thai gained only one, and WavLM lost two. This limits the evidence for automatic Thai selection.

## Which text changes helped?

Each entry counts full-sentence matches out of 36 before selection, with **medium / small** in each cell. All three columns use the same voices, seeds and target script.

| Line | Original | A | B |
|---|---:|---|---|
| Thai keys | 8 / 0 | Phrase spaces · 4 / 0 | กุญแจ → กุนแจ · 13 / 0 |
| Thai meeting | 24 / 0 | Space after พรุ่งนี้ · 24 / 2 | Spaced digit 9 · 27 / 1 |
| Thai shopping | 23 / 20 | Break after ช่วยซื้อ · 19 / 17 | Break after ข้าว · 20 / 20 |
| Japanese meeting | 18 / 17 | 九時 → 9時 · **35 / 34** | Hiragana · 33 / 8 |
| Japanese shopping | 28 / 28 | Comma after を · 24 / 25 | Hiragana · 26 / 29 |
| Japanese train | 27 / 25 | Stronger punctuation · 27 / 23 | Hiragana · 24 / 17 |

**Japanese time.** Replacing 九時 with 9時 gained 17 matches and lost none on each recognizer. Medium recovered 朝 in 35/36 digit takes, up from 20/36. Hiragana was less reliable across recognizers. Small often returned 朝食事 where medium heard 朝くじ. In three additional checks of that disagreement (`th1` and `en1` seed 1729, `ja1` seed 2026), the assistant heard “asa kuji” in both digit and kana versions. These are diagnostic examples outside the shuffled sample.

**Thai keys.** The nonstandard phonetic spelling กุนแจ gained ten medium matches and lost five. The key word appeared in 22 medium transcripts, up from 17. Small failed to recover โต๊ะ in any of the 108 takes, including intelligible examples. The extra spaces increased mean duration from 2.47 to 3.23 seconds and introduced conspicuous pauses. Keep the canonical script for display and treat respelling as an optional retry.

**Shopping and warnings.** Neither shopping prompt showed a consistent gain across recognizers. The comma version of `ja1_ja_shop_a_42` hit the 10.24 s cap and contained unrelated speech. The kana take `th4_ja_shop_b_2026` added several seconds of speech before the request. Both were retained and neither was selected. On the train warning, kana improved ECAPA retrieval from 31 to 34 out of 36 while hurting transcript matches. Better speaker retrieval alone cannot guarantee clear delivery.

The 432 alternatives added exactly 19 minutes of audio, including one cap hit. ECAPA ranked the intended voice first in 419/432 and WavLM in 288/432. All 972 output file hashes were distinct.

## When should we pay for alternative inputs?

Start with the three original seeds. If none both wins ECAPA retrieval and matches the medium transcript, add the six alternative takes and rank the combined pool. This **adaptive** rule triggered on 13 of 72 focus sets. We simulated the savings after rendering all nine for every set.

| Policy on six focus lines | Renders | Medium matches | Small matches | ECAPA first | WavLM first |
|---|---:|---:|---:|---:|---:|
| Original seed 42 | 72 | 39 | 30 | 70 | 49 |
| Three original seeds | 216 | 59 | 39 | 72 | 46 |
| All nine | 648 | 69 | 38 | 72 | 47 |
| Adaptive | **294** | **69** | **42** | **72** | **47** |

Adaptive selection used **54.6% fewer renders** than always trying nine. Relative to three originals it gained ten matches on medium and three on small, with no losses on either metric. Eight of the ten medium gains came from Thai, where small confirmed only one net gain. For Japanese, small improved from 31 to 33 of 36. The adaptive rule still left three medium mismatches. Send unresolved lines to listening review. Render counts do not measure wall time or GPU cost.

## Listening review and a missed failure

An AI assistant first compared two shuffled triples per focus line at fixed voice and seed. It then reviewed four pairs per line comparing seed 42 against adaptive selection. The script was visible and the order and candidate labels were hidden during judgment. The [listening log](listening.csv) records the playback order and clarity notes. The review used level-adjusted 16 kHz previews. The assistant had seen aggregate results. This small check cannot substitute for native listeners.

Of the 24 pairs, five used the identical clip. Among the other 19, the adaptive choice sounded clearer 11 times, the baseline once and seven were tied. All four Japanese meeting pairs favored the adaptive take. In the loss, `th1_ja_shop_2026` sounded cut off during ください. Both recognizers supplied the full ending, and both encoders ranked the voice first. The ECAPA margin favored this 1.60 s take over the complete-sounding 2.24 s seed 42. Check endings explicitly in the next listening study.

## Design and reproducibility

We verified the original references, audio hashes, transcripts and score matrices against [M1.5](../m1_5_robustness/README.md) before combining them with 432 new renders. The original panel has 12 voices × 3 output languages × 5 sentences × 3 seeds. Each of the six focus lines adds 2 inputs × 12 voices × 3 seeds. Every alternative is paired with the original for the same voice and seed. No English rewrites were tested.

The same pinned VoxCPM2 snapshot, MLX generation path, reference encodings, noise streams (42, 1729, 2026), CFG 2, ten steps, codec and speaker encoders were used throughout. Input length can affect timing and stopping. The voice panel and prompts repeat across tests. The six focus lines were chosen after M1.5, so broader language-level effects require new material.

We decoded the complete clips with the target language specified and no text prompt, using the M1.5 Whisper configuration. The [runner](../../src/kao2koe/speech_check.py) verifies both multilingual checkpoint digests. Medium supplies the selector. Small and WavLM are excluded from selection. The two Whisper models can share errors. Neither measures tone or pitch accent directly.

Compare all hypotheses with the **original spoken script**, including for kana or phonetic input. We kept the [M1.5 spelling rules](../../src/kao2koe/robustness_results.py) unchanged. An edit is a word in English or a Unicode code point in Thai and Japanese. A match requires zero edits after normalization. Equivalent readings outside the fixed list can count as misses. Phrase counts test normalized substrings and can include incomplete or otherwise incorrect sentences.

### Evidence

- [Design and ranking rule](protocol.md) · [Exact input strings](scripts.json) · [Candidate records and transcripts](candidates.csv)
- [Per-input comparisons](representations.csv) · [Selected words](phrases.csv) · [Shuffled listening review](listening.csv)
- [Every policy decision](choices.csv) · [Aggregates](policies.csv) · [New ECAPA scores](ecapa.csv) · [New WavLM scores](wavlm.csv)

In the CSVs, `all` spans 180 original sets, and `focus` covers the 72 sets with alternative inputs. Policies `a` and `b` select among three seeds of just that alternative. Gains and losses in `policies.csv` use original seed 42 as the comparator. In `representations.csv` they use each corresponding original seed. Speaker counts mean rank 1 out of 12. Margins are intended cosine minus the strongest rival. Render counts simulate the number of takes each policy would require. We generated the entire pool for the experiment.

### Recompute from public data

From the repository root in a Python 3.12 environment, run the following. Use a fresh output directory.

```sh
python -m pip install -e .
python -m kao2koe.selection --public --out runs/m1.6-public
python -m unittest discover -s tests
```

The [public tests](../../tests/test_selection.py) check the original rows against the M1.5 table, recalculate the alternate voice ranks from the raw matrices and verify the transcript scores, paired results and selected clips.

### Replay the local archive

With the private archive extracted under `PACK`, verify all recording hashes and regenerate the same tables without downloading model weights.

```sh
python -m kao2koe.selection --baseline PACK/baseline --original PACK/m15 --run PACK/m16 --out PACK/recheck
```

### Run new synthesis

Use the [M1.5 Apple silicon environment](../m1_5_robustness/README.md#generate-and-score-locally) with the original M1.3 references at `runs/m1.3` and the M1.5 audio, metadata, transcripts and score matrices at `runs/m1.5`. The original [OpenAI Whisper checkpoints](https://github.com/openai/whisper/blob/main/whisper/__init__.py) are local inputs. Start with a new `runs/m1.6` folder.

```sh
python -m kao2koe.robustness prepare --alternatives --run runs/m1.6
python -m kao2koe.mlx_batch --run runs/m1.6
python -m kao2koe.robustness decode --run runs/m1.6
python -m kao2koe.speech_check --run runs/m1.6 --model /path/to/medium.pt
python -m kao2koe.speech_check --run runs/m1.5 --audit --model /path/to/small.pt
python -m kao2koe.speech_check --run runs/m1.6 --audit --model /path/to/small.pt
python -m kao2koe.robustness wavlm --run runs/m1.6
```

Then switch to the separate M1.5 ECAPA environment.

```sh
python -m kao2koe.robustness ecapa --run runs/m1.6
python -m kao2koe.selection --out runs/m1.6/report
```

Only scripts, automatic transcripts, scores, checksums, listening notes and code are public. Audio previews, full WAVs and weights stay local.
