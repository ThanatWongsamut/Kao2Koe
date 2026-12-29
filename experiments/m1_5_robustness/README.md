# M1.5 · Does a voice survive a change of language, sentence or seed?

**ECAPA-TDNN retrieved the intended reference on 531 of 540 takes (98.3%). WavLM did so on 402 (74.4%).** The largest difference was English → Thai, where ECAPA found the right voice on 56 of 60 takes and WavLM on 17. The more reliable speaker score still leaves a separate question. Did the voice say the right words?

On **75 takes**, both encoders found the intended voice and the transcript differed from the script even after allowing spelling variants. Some differences come from transcription. One clear audible failure came from voice `en3` reading お米と卵を買ってきてください。 On seed 42 the request to buy the items was missing or indistinct. Whisper returned わお、みんなたまご、こっち。 On seeds 1729 and 2026 the full request was audible and transcribed correctly. Both encoders ranked `en3` first on all three.

[Per-take evidence](trials.csv) · [Scripts](scripts.json) · [Listening notes](listening.csv) · [Summary](summary.json) · [Reproduction](#reproduction)

## What changed

We verified the 12 [M1.3 reference WAVs](../m1_3_benchmark/clips.csv) by SHA-256. Four references originated in each language. Each voice read five lines in each of Thai, English and Japanese using seeds 42, 1729 and 2026. The stories cover keys, a walk after rain, a meeting time, shopping and a train warning. The keys line repeats the earlier text. All 540 outputs were newly synthesized with VoxCPM2 in audio-reference mode, without a reference transcript, image, trained adapter or accent instruction.

Each reference-to-output direction has 60 takes (4 voices × 5 lines × 3 seeds). Every first take was kept, including failures. We obtained 540 distinct WAV hashes, 22 min 19.2 s of untrimmed mono 48 kHz PCM24 audio, and no length-cap hits. Clips lasted 1.44–6.88 s. Generation moved to a batched Apple GPU implementation for this experiment. See [backend checks](#backend-checks) before comparing with the CPU pilot.

## Speaker retrieval

For each clip, each encoder ranked all 12 reference WAVs by cosine similarity. The table counts how often the intended voice ranked first. The four-candidate check restricts the comparison to references in the original voice's language.

| Candidate pool and trials | WavLM | ECAPA-TDNN |
|---|---:|---:|
| All 12, same language | 164/180 (91.1%) | 180/180 (100%) |
| All 12, cross-language | 238/360 (66.1%) | 351/360 (97.5%) |
| All 12, overall | 402/540 (74.4%) | 531/540 (98.3%) |
| Four, overall | 489/540 (90.6%) | 536/540 (99.3%) |

Both succeeded 402 times. ECAPA alone succeeded 129 times. Neither succeeded on nine takes. All nine were cross-language, seven used English references, and six involved the train warning.

| Reference → spoken language | WavLM first of 12 | ECAPA first of 12 | Transcript match with variants |
|---|---:|---:|---:|
| Thai → Thai | 46/60 | 60/60 | 39/60 |
| Thai → English | 40/60 | 60/60 | 57/60 |
| Thai → Japanese | 49/60 | 58/60 | 48/60 |
| English → Thai | 17/60 | 56/60 | 42/60 |
| English → English | 59/60 | 60/60 | 57/60 |
| English → Japanese | 21/60 | 57/60 | 39/60 |
| Japanese → Thai | 54/60 | 60/60 | 34/60 |
| Japanese → English | 57/60 | 60/60 | 60/60 |
| Japanese → Japanese | 59/60 | 60/60 | 49/60 |

Both encoders use the [M1.4 checkpoints](../m1_4_encoders/README.md). We resampled each complete signal to 16 kHz with SciPy polyphase filtering and L2-normalized each embedding. The published [WavLM](wavlm.csv) and [ECAPA](ecapa.csv) matrices contain 12 cosines per clip rounded to six decimals. Rankings use these scores and count ties against the intended reference. The margin is the intended score minus the strongest rival. Compare ranks across encoders because their raw cosine scales differ.

## Pronunciation and intelligibility

We used Whisper medium for all takes and separately listened to a systematic sample. Transcript agreement is a **wording check**. It cannot certify Thai tones, Japanese pitch accent, English stress or naturalness. Whisper may correct an error, choose another spelling or mishear a clear word.

| Output | Language detected | Literal match | Match with variants | Literal error rate |
|---|---:|---:|---:|---:|
| Thai | 179/180 | 91/180 | 115/180 (63.9%) | 8.43% CER |
| English | 166/180 | 141/180 | 174/180 (96.7%) | 3.30% WER |
| Japanese | 178/180 | 90/180 | 136/180 (75.6%) | 8.02% CER |
| All | 523/540 | 322/540 | 425/540 (78.7%) | — |

- **Decoding.** We checked the original multilingual `medium.pt` digest, loaded it into MLX Whisper in FP16, and used fused encoder attention. For ASR only, we resampled to 16 kHz and prepended 0.5 s of silence. Language detection ran independently. Transcription specified the target language with greedy decoding, no text prompt, no timestamps and an 80-token cap. A detection miss alone cannot establish a language switch.
- **Literal match.** Apply Unicode NFKC, case folding and punctuation removal. Compare English words or Thai and Japanese Unicode code points excluding whitespace. The error rate divides total edit distance by total reference units. English word error rate and character error rates use different units.
- **Match with variants.** The [scoring rules](../../src/kao2koe/robustness_results.py) also allow spellings such as 9 and nine, 卵 and 玉子, or やんだ and 止んだ. Some rules were added after inspecting transcripts, so this secondary measure is exploratory. For the English meeting time, spelling normalization raised matches from 3/36 to 36/36. Japanese meeting time rose from 0/36 to 18/36. Thai keys stayed at 8/36, with repeated substitutions such as คุณแจ้ for กุญแจ.
- **Listening.** An AI assistant reviewed [45 clips](listening.csv) selected independently of scores, one per direction and sentence, rotating all 12 voices and using each seed 15 times. It marked 35 intelligible (`Clear`), six with sounds needing review, three with added sounds and one wording mismatch. Flags included the start of พรุ่งนี้, the vowel in 朝 and final consonants in “eggs”. Two follow-up listens to the other shopping takes described above are excluded from those counts. This was an unblinded spot check. Human listener recognition and native-speaker pronunciation ratings remain open.

## Stability across seeds

| Seed | WavLM first of 12 | ECAPA first of 12 | Transcript match with variants |
|---|---:|---:|---:|
| 42 | 134/180 | 177/180 | 133/180 |
| 1729 | 130/180 | 176/180 | 148/180 |
| 2026 | 138/180 | 178/180 | 144/180 |

Holding voice, output language and sentence fixed gives [180 sets of three takes](triplets.csv). ECAPA retrieved the voice on all three seeds in 174 sets (96.7%). WavLM did so in 113 sets (62.8%).

| Successes among three seeds | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| WavLM first of 12 | 29 | 13 | 25 | 113 |
| ECAPA first of 12 | 0 | 3 | 3 | 174 |
| Transcript match with variants | 12 | 22 | 35 | 111 |

A different seed sometimes helped, but 12 sets had no wording match on any seed. The next test should compare alternative spellings of the Thai keys and Japanese time prompts with fixed voices and seeds. Ask native listeners to distinguish synthesis errors from transcription errors. Include short warnings and English references in a separate blinded voice test.

For this panel, use ECAPA as the primary retrieval check and keep WavLM to flag disagreements. The 540 takes reuse 12 synthetic voices from one generator, five scripts per language and three noise streams. M1.3 also used WavLM during reference screening. These are descriptive results for a fixed panel. They do not establish preferred voices for images or predict recognition by listeners.

See the breakdowns by [voice](voices.csv), [sentence](sentences.csv), [seed](seeds.csv), [direction](cells.csv) and [output language](languages.csv). In grouped files, `*_top12` and `*_top4` count first places for each pool size. The `language` field counts correct language detections.

## Backend checks

The [MLX runner](../../src/kao2koe/mlx_batch.py) uses the [pinned VoxCPM2 snapshot](../m1_3_benchmark/design.json) on an Apple M1 Pro with 32 GB unified memory. It loads the BF16 weights into FP16, caches masked reference prefixes, and runs 15 batches of 36 with independent stopping. The original PyTorch codec handles reference encoding and waveform decoding on CPU. Each seed defines a CPU BF16 Gaussian noise stream replayed across prompts and voices. Sampling uses 10 steps, guidance 2.0 and a limit of the smaller of 64 patches or six times the text token count plus ten.

In a preflight comparison on `en1_en_keys_42`, the first predicted patch had a Pearson correlation of 0.999973 with the PyTorch CPU path. The outputs stopped at different lengths, 16 patches on CPU and 17 on MLX. This single check cannot establish numerical equivalence. Compare the encoders on the same M1.5 clips here. Changes from M1.4 may reflect the backend as well as the sentences and seeds.

## Reproduction

Run from the repository root. To verify the published ranks, transcripts' edit distances and aggregate tables from the two score matrices and the per-take records, use a fresh Python 3.12 environment.

```sh
python -m pip install -e .
python -m unittest discover -s tests
```

### Rebuild from the private recording archive

With the M1.5 archive unpacked under `PACK`, the following verifies the original references and the audio digests against the transcript and score records, then rebuilds the report tables in a new directory. No model downloads are required.

```sh
python -m kao2koe.robustness_results --baseline PACK/baseline --run PACK/m15 --out PACK/recheck
diff -r PACK/m15/report PACK/recheck
```

### Generate and score locally

Generation requires Apple silicon, a local copy of the pinned VoxCPM2 snapshot in the Hugging Face cache and the original M1.3 run under `runs/m1.3` (or copy the archive's `baseline` folder there). Freshly synthesized references may have different hashes. Use an empty `runs/m1.5` directory. The recorded generation environment used Python 3.12.12, VoxCPM 2.0.3, PyTorch 2.14.0, Transformers 5.16.1, MLX 0.33.0 and MLX Whisper 0.4.3.

```sh
python -m pip install -e '.[voxcpm,similarity,apple]'
python -m kao2koe.robustness prepare
python -m kao2koe.mlx_batch
python -m kao2koe.robustness decode
python -m kao2koe.speech_check --model /path/to/medium.pt
python -m kao2koe.robustness wavlm
```

Switch to a separate Python 3.12 environment for SpeechBrain 1.0.3 with PyTorch and torchaudio 2.6.0. Keep the same working directory.

```sh
python -m pip install -e '.[ecapa]'
python -m kao2koe.robustness ecapa
python -m kao2koe.robustness_results
```

Both scoring phases support `--checkpoint` and `--offline` for local model files as in M1.4. The report appears in `runs/m1.5/report`. Score matrices live one level above it. Recordings, raw embeddings and model weights stay out of the public repository.
