# M1.2 · Does the voice carry across languages?

**English was closest to the English reference. Thai and Japanese were closest to each other.** All three outputs scored closer to the original than to either recording made with a different voice description. When only the random seed changed, Thai and Japanese both scored closer to one of the alternatives. This pilot cannot establish that listeners would recognize the character.

[Full clip scores](full.csv) · [Two-second scores](center_2s.csv) · [Run metadata and means](summary.json) · [M1.1 listening notes](../m1_voice_identity/results.md)

## One voice, two sets of takes

VoxCPM2 generated a 6.72-second English reference about a notebook. Each output used that same WAV to ask about a walk after the rain. The [M1.1 listening set](../m1_voice_identity/results.md#follow-ups) was chosen before scoring. It replaces the unclear Thai first take with `th7`, which used longer wording and a Bangkok Thai delivery instruction. English and Japanese are the same files in both sets.

| Comparison | First takes | Listening set |
|---|---:|---:|
| Reference ↔ Thai | 0.715 | 0.733 |
| Reference ↔ English | 0.965 | 0.965 |
| Reference ↔ Japanese | 0.714 | 0.714 |
| **Mean against reference** | **0.798** | **0.804** |
| Thai ↔ English | 0.781 | 0.807 |
| Thai ↔ Japanese | 0.865 | 0.861 |
| English ↔ Japanese | 0.744 | 0.744 |
| **Mean across output pairs** | **0.796** | **0.804** |

These are cosine similarities on a scale from −1 to 1. Higher scores mean closer speaker embeddings. Each mean weights three pairs equally and excludes self-comparisons. Scores are rounded after calculation. There is no calibrated pass threshold or probability of a correct match here.

**Keep pronunciation separate.** The Thai take closest to the reference was `th3` (0.809), whose first word was uncertain in M1.1. The two clear Thai retries were close to each other (0.982 for `th7` ↔ `th8`). The Japanese takes scored 0.975 against each other. Selecting solely by reference similarity would have favored the questionable Thai take.

## Can the encoder pick out the original?

We generated four additional readings of the same English story from text alone. [A and B](controls.json) kept the original voice description and changed the seed. They scored 0.989 and 0.958 against the original. Because these recordings were so similar, we added C and D using the same two alternate seeds with different descriptions. C requested a higher, brighter female voice and D a deep, gravelly male voice. They scored 0.799 and 0.287 against the original.

| Listening clip | Original | Best of A/B | Margin | Best of C/D | Margin |
|---|---:|---:|---:|---:|---:|
| Thai (`th7`) | 0.733 | B · 0.779 | −0.046 | C · 0.596 | +0.136 |
| English (`en`) | 0.965 | B · 0.960 | +0.005 | C · 0.769 | +0.195 |
| Japanese (`ja`) | 0.714 | B · 0.716 | −0.002 | C · 0.676 | +0.038 |

A positive margin means the original outranked both alternatives in that group. English and Japanese were within 0.006 of B. These comparisons are exploratory. New seeds can generate nearly the same voice, and the four recordings have no independently verified speaker labels. The rankings cannot be interpreted as speaker identification accuracy.

## Sensitivity to clip length

We also compared the middle two seconds of every eligible recording, including the reference. The listening set scored 0.703 for Thai, 0.917 for English and 0.607 for Japanese against the cropped reference. The mean fell from 0.804 to 0.742. All three now ranked a same-description alternative first. The 1.76-second `th4` was excluded only from the cropped matrix. Cropping changes the sounds and pauses included as well as the duration.

## Method

1. Verify the M1.1 manifests, audio hashes and reference reuse. Include all eight follow-ups and four synthetic comparisons for 16 recordings in total.
2. Resample mono PCM from 48 to 16 kHz with SciPy polyphase filtering. Encode each clip separately, without padding or silence removal.
3. Extract one 512-dimensional vector using [Microsoft WavLM Base Plus SV](https://huggingface.co/microsoft/wavlm-base-plus-sv) in evaluation mode on CPU. The [scorer](../../src/kao2koe/similarity.py) pins the checkpoint revision, verifies file hashes and checks model loading. L2-normalize the vectors and compute pairwise dot products in float64.
4. Repeat with centered two-second excerpts. A second full run on the same files reproduced both CSVs and the summary byte for byte. Only scores, settings and file fingerprints are published. Audio stays local and embeddings are held in memory.

## Reproduce the run

Use Python 3.12 from the repository root. Skip synthesis steps for recordings you already have. The [pilot guide](../m1_voice_identity/README.md) covers checkpoint setup. Different environments may generate different WAVs. Compare input hashes in [summary.json](summary.json) before comparing exact scores.

```sh
python -m pip install -e '.[voxcpm,similarity]'
python -m kao2koe.pilot design --device cpu
python -m kao2koe.pilot render --device cpu
python -m kao2koe.variants th2 th3 th4 th5 ja2 th6 th7 th8
python experiments/m1_2_similarity/controls.py
python -m kao2koe.similarity --variants experiments/m1_voice_identity/variants.json --controls runs/controls
python -m unittest discover -s tests -v
```

The scorer reads `runs/m1.1` and writes to a new `runs/m1.2` directory. Override them with `--pilot` and `--out`. Omit both `--variants` and `--controls` to score the baseline alone. Use `--offline` after caching the encoder or supply `--model-dir` with the pinned files.

## What would resolve the uncertainty?

This run has a single synthetic target voice, one English reference, one scene and a single encoder. Language, phonetics, delivery and duration vary together. The English advantage could reflect any combination of these factors. Next, use the [planned 12-speaker test](../../docs/research-plan.md#can-listeners-recognize-the-same-speaker) with four references per language, multiple lines per speaker and similar-sounding alternatives with known identities. Compare the rankings with blinded listener choices across all nine language combinations. Collect native pronunciation ratings separately.
