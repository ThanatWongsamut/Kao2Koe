# M1.3 · Can VoxCPM2 keep 12 synthetic voices distinct?

**WavLM ranked the intended voice first in 23 of 36 trials.** The score was 10/12 when the output stayed in the reference language and 13/24 when the language changed. Only four voices ranked first in all three languages (`th3`, `ja1`, `ja3`, `ja4`). The most difficult direction was English → Thai. None of the four English voices ranked first for its Thai output.

[Cell results](cells.csv) · [All trials](trials.csv) · [Reference comparisons](references.csv) · [Full score matrix](scores.csv) · [Reproduction](#reproduce-the-benchmark)

## All nine directions

Each cell shows **how often the intended voice ranked first among 12** and the mean cosine similarity to the intended reference. Each row uses the same four voices in all three columns. This is a speaker embedding test on a single neutral sentence per language. The [planned listener study](../../docs/research-plan.md#can-listeners-recognize-the-same-speaker) uses a different task and acceptance criteria.

| Reference ↓ / Output → | Thai | English | Japanese |
|---|---:|---:|---:|
| Thai | **2/4** · 0.891 | **2/4** · 0.877 | **3/4** · 0.939 |
| English | **0/4** · 0.709 | **4/4** · 0.976 | **1/4** · 0.784 |
| Japanese | **3/4** · 0.894 | **4/4** · 0.870 | **4/4** · 0.953 |

| Trials | First among 12 | First among 4 from the source language | Mean cosine | Mean margin against closest other reference of 11 |
|---|---:|---:|---:|---:|
| Same language | 10/12 (83.3%) | 11/12 | 0.940 | +0.133 |
| Cross-language | 13/24 (54.2%) | 19/24 | 0.845 | −0.008 |
| All | 23/36 (63.9%) | 30/36 | 0.877 | +0.039 |

**Why rank matters.** The Thai voice `th2` scored 0.905 against its Japanese output, but the Japanese reference `ja2` scored 0.942 against that output. A high cosine alone would have missed this confusion. In 8 of the 11 cross-language misses, the winning reference was in the output language. The encoder may respond to language or delivery, the renderer may change the voice, or both effects may be present.

**What changed with fewer choices?** Restricting the pool to each voice's source language gave Thai references 8/8 cross-language matches, Japanese 7/8 and English 4/8. The corresponding results among all 12 voices were 5/8, 7/8 and 1/8. The English group had the largest drop from its same-language performance. English → Thai still had two misses in the smaller pool.

## What to test next

Prioritize English → Thai and English → Japanese. Reuse these four English references with multiple lines and seeds, compare a second speaker encoder, and ask blinded listeners to choose between the intended voice and a close alternative. Include Japanese → English as a positive comparison. Vary the reference language for the same identity when possible. The longer Japanese references and different voice designs make it premature to choose Japanese as the default reference language.

## Speech checks

The neutral lines come from the [research plan](../../docs/research-plan.md#draft-listening-materials). Each output used a new sentence about the keys, separate from the notebook story used for reference audio.

| Target | Intended line | Automatic language label matched | Exact transcript match |
|---|---|---:|---:|
| Thai | วางกุญแจไว้บนโต๊ะข้างประตูแล้วนะ | 12/12 | 3/12 |
| English | I left the keys on the table by the door. | 12/12 | 12/12 |
| Japanese | 鍵はドアのそばのテーブルに置いておいたよ。 | 12/12 | 9/12 |

[Whisper medium transcripts](transcripts.csv) are diagnostic. We added 0.5 seconds of leading silence for this check only. Whisper first predicted the language without a hint and matched the intended language on all 12 references and all 36 outputs. We then decoded greedily with the expected language, no transcript prompt and no timestamps. Exact matches ignore case, whitespace and punctuation after NFC normalization. Spelling and script differences count as mismatches, even when two readings sound alike. A recognizer can also mishear a correct word.

Listening spot checks found extra opening sounds before the requested line in `th2_th`, `en1_ja` and `en4_ja`. The recognizer repeatedly wrote คุณแจ้ for กุญแจ in Thai. The exact-match count penalizes this even when the sentence is understandable. The `ja4` reference illustrates another limitation. The transcript used hiragana for the whole story, including けさ for 今朝. One possible content error deserves particular attention. The Japanese output from `th3` ranked first with cosine 0.950, but its opening sounded different from 鍵は and Whisper returned モリーは. Native review is still needed for pronunciation and naturalness.

VoxCPM2 produced 107.84 seconds of target speech in 793.62 seconds of measured rendering and file checks. This excludes reference design, model initialization and scoring. Local CPU load varied. We used VoxCPM2 2.0.3 on Apple Silicon with BF16 model weights, 10 inference steps and guidance 2.0. Every first take passed the mono 48 kHz, 24-bit PCM integrity checks. A separate pass re-encoded the files and confirmed all intended cosine scores to six decimals and all 36 rankings. The reference comparisons were identical before and after rendering.

## How we selected the references

Before rendering the targets we compared every pair of reference recordings. We used 0.90 as an exploratory review flag after near-duplicates in M1.2. This is a selection rule for this run, not a verified boundary between speakers. Screening with the same encoder used for evaluation can make retrieval easier. We kept some very similar voices to make the test challenging.

| Initial issue | Decision before output synthesis |
|---|---|
| The first two Thai designs scored 0.916 against each other. | Replaced the first design. The retained pair scored 0.838. |
| The first Thai `th3` design had a noisy, unclear opening. | A clearer candidate scored 0.941 against `th4`. Kept the original and flagged the opening. |
| The first `ja1` had extra syllables. Its similarity to `ja2` was 0.922. | A replacement scored 0.945 against `ja2`. A second replacement reduced that score to 0.898. |
| The first `ja4` scored 0.955 against `ja2`. | Another attempt exceeded the duration limit. One scored 0.964. A Japanese description yielded a voice whose nearest neighbor was `ja3` at 0.818. A backup in progress was stopped. |

The [66 final reference pairs](references.csv) ranged from 0.113 to 0.898 with a median of 0.614. All 12 references have distinct hashes. [Unselected designs](unselected.json) include six completed candidates and two interrupted attempts. Descriptions and seeds changed together, so these comparisons cannot identify which part of a prompt caused the difference. A 95-step cap on the final `ja4` candidate was never reached. It stopped naturally after 59 steps.

Reference durations range from 4.00 to 12.16 seconds. Several Japanese references misread the opening 今朝. We retained the original recordings with no edits and used no transcript to condition the target speech. The resulting variation in reference quality is a limitation of this screen.

## How to read the test

Each ID starts with its reference language. The four designs in each language requested two adult female voices and two adult male voices with different pitch, texture and delivery. These are design intentions. There are no human speaker labels. The 12 recordings use different prompts and seeds, so this is a test of distinguishable synthetic voices. It cannot establish how many underlying speakers the generator represents.

- **Reference.** Each voice read a version of the notebook story. We reused the original M1.1 reference as `en1` and M1.2 comparisons C and D as `en2` and `en3`. The other nine references were generated for M1.3. [Designs, scripts and settings](design.json) · [Audio hashes and timings](clips.csv)
- **Output.** A fresh VoxCPM2 process used each saved reference WAV directly for three new lines. There was no reference transcript, continuation, image model, accent instruction or manual correction. Each target used the design seed plus 1 (Thai), 2 (English) or 3 (Japanese). Each voice contributed exactly one first take to each target. [Individual trials](trials.csv)
- **Scoring.** As in [M1.2](../m1_2_similarity/README.md), resample each full mono WAV from 48 to 16 kHz with SciPy polyphase filtering. Extract one 512-dimensional [WavLM Base Plus SV](https://huggingface.co/microsoft/wavlm-base-plus-sv) embedding per file on CPU, L2-normalize, then take pairwise dot products. No padding, cropping or silence removal. [All 48 × 48 scores](scores.csv) · [Encoder revision and runtime](summary.json)
- **Ranking.** Compare each output with the 12 references, then separately with the four references sharing the intended source language. Rank 1 requires a strictly higher cosine than every competitor. Margin equals the intended cosine minus the highest competing cosine in that pool. A negative margin means a different voice ranked first. No pass threshold is applied to output cosine.
- **Scope.** Every cell contains four voices. One changed outcome moves a cell by 25 percentage points. The same voices recur across a row, and each source group contains different voices. Target text, language, seed and duration also vary. This design cannot isolate language effects or estimate a listener recognition rate.

## Reproduce the benchmark

Run from the repository root with Python 3.12. A fresh run synthesizes all references, including the three we reused. Confirm hashes before comparing exact values. Regeneration can vary by runtime and hardware.

```sh
python -m pip install -e '.[voxcpm,similarity]'
python -m kao2koe.benchmark design
python -m kao2koe.benchmark screen
# Review runs/m1.3/screen/references.csv and listen before rendering.
python -m kao2koe.benchmark render
python -m kao2koe.benchmark score
python -m unittest discover -s tests -v
```

The [runner](../../src/kao2koe/benchmark.py) checks saved prompts, seeds, WAV hashes, signal measurements and reference links. Design and render resume from verified files. Use a fresh `--run` directory for a changed design. The scoring commands take `--out` for a new report directory and `--model-dir` for a local copy of the pinned WavLM files. Use `--offline` for cached checkpoints. Only the similarity extra is needed for scoring existing WAVs.

For the optional [transcript check](transcribe.py), use a separate environment with FFmpeg on PATH, PyTorch, openai-whisper and the official multilingual medium checkpoint. Run `python experiments/m1_3_benchmark/transcribe.py --model /path/to/medium.pt`. The local run used openai-whisper 20231117 and PyTorch 2.6.0. The script verifies the checkpoint digest. No hosted transcription service is used.

The [data policy](../../docs/data-policy.md) applies. Keep synthetic audio, embeddings and weights local. This repository contains numerical results, automatic transcriptions of project scripts and reproducible code.
