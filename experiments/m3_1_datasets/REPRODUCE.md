# Reproducing the M3.1 measurements

The audit reads local files and prints aggregate JSON. The repository contains no sample media. Review [source terms](README.md) and the [data policy](../../docs/data-policy.md) before acquiring any inputs. Use a private directory outside version control. Audio files and metadata suffice. There is no requirement to download avatar videos or actor recordings.

## Pinned sources

Save the Hugging Face dataset API response for a revision using `https://huggingface.co/api/datasets/{owner}/{repo}/revision/{sha}`. The script uses the SHA, file listing or card schema. Download individual files from the same revision using `https://huggingface.co/datasets/{owner}/{repo}/resolve/{sha}/{path}`. Avoid running dataset repository code.

| Source | Revision | Local audit inputs under $ROOT |
|---|---|---|
| [laion/6k-diverse-reference-voices](https://huggingface.co/datasets/laion/6k-diverse-reference-voices) | `5c470e318465b90b69e28ebe4558e67c95e023ff` | `metadata.parquet` and the basenames of `data/voices-0000.tar` through `data/voices-0002.tar` at root |
| [TTS-AGI/moss-reference-voices-consolidated](https://huggingface.co/datasets/TTS-AGI/moss-reference-voices-consolidated) | `71184046ff5bf57b7f6425456f2c4886b7790ed5` | Card only for provenance |
| [kizuna-intelligence/AItuber-Persona-Voices-JA](https://huggingface.co/datasets/kizuna-intelligence/AItuber-Persona-Voices-JA) | `f2221e7044df45647f279bc4d5bbc54370547372` | API response as `ja.json`, 25 original `data/train-xxxxx-of-00025.parquet` files or the projections described below |
| [DataPilot/AItuber-Personas-Japan](https://huggingface.co/datasets/DataPilot/AItuber-Personas-Japan) | `f5c787dd835c68b1d72c666370ba4b0ec64e90a9` | `aituber_personas.jsonl` as `personas.jsonl` |
| [neosapience/TA2.0_animation_dataset](https://huggingface.co/datasets/neosapience/TA2.0_animation_dataset) | `d1e554cede78d0830349e1fbfb19f7e2a011460b` | API response as `ta.json`, `metadata.parquet` as `ta-metadata.parquet` |
| [CREMA-D Git tree](https://api.github.com/repos/CheyneyComputerScience/CREMA-D/git/trees/1658cd342dff90010aa843eaeebd53610a08b1dc?recursive=1) | `1658cd342dff90010aa843eaeebd53610a08b1dc` | Recursive tree JSON as `crema.json` |

For this run, HTTP range reads retrieved the Japanese Parquet footers, non-audio columns and first row group of shards 0, 12 and 24. An equivalent local layout is `ja-meta/00.parquet` through `ja-meta/24.parquet` with all fields except audio, plus `qa-00.parquet`, `qa-12.parquet` and `qa-24.parquet` with all columns of the first 100 rows of those shards. The script cross-checks the metadata of each sample against its shard. The original files take precedence if present. This deterministic sample is clustered by persona. It cannot provide an unbiased failure rate.

## Commands

Use the repository environment with Python 3.12. This run used PyArrow 25.0.1, NumPy 2.5.2, SoundFile 0.14.0 and libsndfile 1.2.2. JSON uses sorted keys. The optional language test uses SciPy 1.18.1, PyTorch, the Apple MLX environment from [M1.5](../m1_5_robustness/README.md) and the existing [Whisper small checkpoint check](../../src/kao2koe/speech_check.py). Use local MP3-capable libsndfile.

```sh
umask 077
export PYTHONPATH=src
D=experiments/m3_1_datasets
python "$D/audit.py" "$ROOT" > "$ROOT/measured.json"
diff -u "$D/results.json" "$ROOT/measured.json"
python "$D/audit.py" "$ROOT" --small "$SMALL_CHECKPOINT" > "$ROOT/detected.json"
diff -u "$D/language.json" "$ROOT/detected.json"
python -m unittest discover -s tests -p 'test_dataset_audit.py'
```

- The LAION index and three shard checksums are fixed in code. Only the named `char` audio entries are read into memory. The last archive also contains non-character entries which the audit skips. The preferred set reuses existing recordings. Count each ID once.
- Audio uses decoded float32 samples, per-file RMS relative to full scale and a peak check at absolute value ≥1. A separate warning requires ≥3 consecutive samples at absolute value ≥0.9999 in one channel. These measures can overlap. Quiet means below −40 dBFS. PCM duplicates compare exact decoded sample bytes within a group. This misses re-encodes and shared speaker identities. Quantile arrays contain p10, median and p90.
- Whisper small estimates the language of the original demos only. The input is mono 16 kHz with 0.5 s of leading silence, padded or trimmed to the model window. No language prompt, transcript or identity model was used. Model probabilities are uncalibrated and hardware differences can affect marginal results.
- Japanese text uses Unicode NFKC and whitespace removal. Joins check zero-based position, persona ID, name occurrence and unique utterance keys. Name presence is a consistency check. We have no human labels for voice fit. TA2.0 scores are supplied estimates. CREMA-D counts use the intersection of WAV and FLV stems.
