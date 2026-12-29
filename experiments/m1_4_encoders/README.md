# M1.4 · Does the choice of speaker encoder change the result?

**ECAPA-TDNN ranked the intended reference first for all 36 clips. WavLM did so for 23.** English → Thai changed from 0/4 with WavLM to 4/4 with ECAPA. The recordings were identical. The English → Thai result in [M1.3](../m1_3_benchmark/README.md) therefore depends on the encoder. It does not establish that VoxCPM2 lost the character’s voice in Thai.

[Paired trials](trials.csv) · [Language pairs](cells.csv) · [ECAPA matrix](scores.csv) · [WavLM matrix](../m1_3_benchmark/scores.csv) · [Run metadata](summary.json)

## Ranking the same 12 references

Each output was generated from one of 12 synthetic reference WAVs. We asked whether the encoder ranked that particular WAV ahead of the other 11. Each cell shows **WavLM → ECAPA-TDNN** first-place counts for four voices. No candidate or first take was replaced.

| Reference ↓ / Output → | Thai | English | Japanese |
|---|---:|---:|---:|
| Thai | 2 → 4 | 2 → 4 | 3 → 4 |
| English | **0 → 4** | 4 → 4 | **1 → 4** |
| Japanese | 3 → 4 | 4 → 4 | 4 → 4 |

| Trials | WavLM, 12 choices | ECAPA, 12 choices | WavLM, 4 choices | ECAPA, 4 choices |
|---|---:|---:|---:|---:|
| Same language | 10/12 | 12/12 | 11/12 | 12/12 |
| Cross-language | 13/24 | 24/24 | 19/24 | 24/24 |
| All | 23/36 | 36/36 | 30/36 | 36/36 |

For the smaller pool, we used only the four references in the intended source language. Across all 12 choices, both encoders found the correct reference 23 times and ECAPA alone found it 13 times. Of those disagreements, 11 were cross-language and seven involved English references. No trial favored WavLM alone.

## Where the scores are closest

The margin is the intended cosine minus the highest competing cosine. Positive means the intended recording won. The encoders have different score distributions, so compare ranks and inspect margins within each model. Cosines are not probabilities.

| Clip | WavLM rank | WavLM margin | ECAPA rank | ECAPA margin | Closest ECAPA rival |
|---|---:|---:|---:|---:|---|
| `en1_th` | 8 | −0.293 | 1 | +0.012 | `th1` |
| `en1_ja` | 6 | −0.096 | 1 | +0.055 | `ja1` |
| `en4_th` | 3 | −0.084 | 1 | +0.144 | `th1` |

These were the three narrowest ECAPA wins. For the original M1.1 voice speaking Thai, ECAPA scored `en1` at 0.410 and `th1` at 0.397. WavLM scored `en1` at 0.627 and chose `th2` at 0.920. The higher intended cosine belonged to the encoder that missed the match.

| Mean cosine within each model | Same language | Cross-language | All |
|---|---:|---:|---:|
| WavLM | 0.940 | 0.845 | 0.877 |
| ECAPA-TDNN | 0.729 | 0.598 | 0.641 |

Both models gave lower average similarity when the output language changed. ECAPA’s mean margin also narrowed from +0.428 to +0.332. Its closest case warrants listening even though every intended voice ranked first.

## Can the outputs be matched without the references?

As an exploratory check we removed all 12 reference recordings. Each generated line served as a query against the 12 generated lines in each of the other two languages. The expected match was the line made from the same reference. No query could match itself.

| Query → candidates | WavLM | ECAPA-TDNN |
|---|---:|---:|
| Thai → English | 8/12 | 12/12 |
| Thai → Japanese | 9/12 | 12/12 |
| English → Thai | 7/12 | 12/12 |
| English → Japanese | 8/12 | 12/12 |
| Japanese → Thai | 7/12 | 12/12 |
| Japanese → English | 7/12 | 12/12 |
| **Total** | **46/72** | **72/72** |

These [72 directional comparisons](output_matches.csv) reuse the same 36 outputs and are reported separately. Reversing the search changes the competing candidates, so the two directions can yield different results.

## What this changes for Kao2Koe

Use ECAPA as a second check on WavLM failures. Retain both rankings and send disagreements and close wins for blinded listening before changing the renderer. Start with `en1_th` and `en1_ja`. Include clips where both encoders agreed and randomize the order of the alternatives.

The known label is which synthetic recording conditioned VoxCPM2. Listeners may hear different cues. The 12 voices were screened using WavLM, each language used only one neutral target sentence, and all audio came from one generator. Multiple outputs share each reference. An encoder could exploit recording characteristics or synthesis artifacts. This small result does not demonstrate perfect perceived identity, naturalness, pronunciation or generalization to unseen voices. See the [M1.3 speech checks](../m1_3_benchmark/README.md#speech-checks) for content errors.

## Reproduce the comparison

Use Python 3.12 in a separate environment. The [comparison runner](../../src/kao2koe/encoders.py) reads the original M1.3 run or the extracted private recording pack. Point `--run` at the folder containing `design.json` and the 12 voice directories. Only the public score analysis and tests can be repeated without those recordings.

```sh
python -m pip install -e '.[ecapa]'
python -m kao2koe.encoders --run runs/m1.3 --out runs/m1.4
python -m unittest discover -s tests -v
```

The first run downloads the [pinned SpeechBrain checkpoint](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/tree/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286). To use a local copy, pass `--offline --checkpoint /path/to/embedding_model.ckpt`. Use an unused output folder. For a separate WavLM rerun follow the [M1.3 scoring procedure](../m1_3_benchmark/README.md#reproduce-the-benchmark) with a new `--out` directory.

1. Check the original design, the [48 input hashes](../m1_3_benchmark/clips.csv), reference links, seeds and prompts. The comparison rejects regenerated or substituted recordings.
2. Use the same full 48 kHz mono WAVs, SciPy polyphase resampling to 16 kHz and one unpadded float32 waveform per call. No audio was synthesized, cropped or silence-trimmed for M1.4.
3. Follow the [SpeechBrain settings](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/blob/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/hyperparams.yaml) with 80 mel bands and per-utterance mean subtraction. Load the verified embedding weights strictly on CPU. Extract 192 features without global embedding centering, then apply the same L2 normalization and float64 dot products used for WavLM’s 512 features.
4. Reuse the M1.3 ranking function. Ties count against the intended voice. The runner reads the published six-decimal WavLM matrix, which can affect the last decimal of derived means or margins. All WavLM ranks matched M1.3.

**Verification.** A fresh WavLM run reproduced all six M1.3 score artifacts byte for byte. A second ECAPA run from the extracted recording pack matched all five M1.4 result files. A separate check using SpeechBrain’s `EncoderClassifier.encode_batch(normalize=False)` and PyTorch cosine similarity reproduced all winners and matched the ECAPA matrix within 0.000001. Replacing SciPy resampling with TorchAudio also preserved all 36 winners, with a minimum margin of 0.0116.

Original recordings, embeddings and checkpoint weights stay out of the repository. See [third-party notices](../../THIRD_PARTY_NOTICES.md) and the [data policy](../../docs/data-policy.md).
