# M1.1 · One voice, three languages

Can VoxCPM2 reuse a saved synthetic voice for a Thai, English, and Japanese line after restarting the process? This pilot tests the speech path before introducing character images. It needs no human voice sample, image model, or adapter training.

[Read the pilot observations](results.md) · [Inspect the prompts and model revision](pilot.json) · [See the full study design](../../docs/research-plan.md)

## Run from the repository root

Use Python 3.12 and a fresh environment. The first run fetches the pinned [VoxCPM2 checkpoint](https://huggingface.co/openbmb/VoxCPM2/tree/32279effe8c19989596f05d353d1447f51d9e915). Allow roughly 5 GB for model files, plus dependencies and space for system swap. The pilot does not require an image generator.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[voxcpm]'
python -m kao2koe.pilot design --device cpu
python -m kao2koe.pilot render --device cpu
python -m kao2koe.verify --preview
```

If the snapshot is already cached, add `--offline` to each synthesis command. The explicit CPU option uses a memory-mapped loader for the pinned checkpoint and a 1,024-position cache for short utterances. It skips random initialization of large matrices only while constructing the network in the single-process CLI, then strictly loads all parameters. The `auto`, `mps`, and `cuda` options use the standard VoxCPM loader. The CPU run is the tested path.

1. **Design.** Generate a new voice from the English description and notebook story in `pilot.json`. Save the WAV and its SHA-256 digest.
2. **Render.** In a second process, verify the saved configuration and reference, then pass the original WAV directly to VoxCPM2 for each line. Every line uses a distinct, fixed seed. No generated line becomes the reference for the next.
3. **Verify.** Recompute hashes and measurements from disk. The optional preview concatenates the original Thai, English and Japanese outputs with half-second gaps. It never replaces the individual takes.

The default output directory is `runs/m1.1/`. Use the same `--out runs/another-name` for all commands to start a new trial. Design requires a new directory. If a run fails partway through rendering, keep it for diagnosis and start a fresh run. Copying just the original `reference.wav` and `reference.json` into a new directory lets you rerun the render phase without redesigning the voice.

## Repeat the pronunciation comparison

After the baseline, choose any new take IDs from [variants.json](variants.json). Each entry supplies a target language, a seed, and optional delivery instructions. By default the spoken line comes from the original manifest. An optional fourth field replaces the spoken line for a separately labeled wording test.

```sh
python -m kao2koe.variants th2 th3 th4 th5 ja2 th6 th7 th8
```

For a controlled comparison, listen to `th.wav` and `th2.wav` together. They share the same seed, voice and Thai text. Only the second includes an English delivery instruction. The baseline remains available even if a follow-up sounds better. Variant IDs are never overwritten.

## Inspect the local files

| File | Purpose |
|---|---|
| `reference.wav`, `reference.json` | Synthetic voice, design prompt, runtime, seed and hash |
| `th.wav`, `en.wav`, `ja.wav` | Unselected first takes |
| `results.json` | Input reference hash, generated file hashes, settings, durations, synthesis time, signal peaks and RMS levels |
| `preview.wav` | Optional baseline listening copy |
| `th2.wav`, `th2.json`, etc. | Additional takes and their actual prompts, seeds and reference hashes |

The writer requires finite mono audio at 48 kHz, 0.6–20 seconds long, with RMS of at least −60 dBFS. It attenuates peaks above 0.98 before writing 24-bit PCM and records any gain change. These checks catch file problems. Assess pronunciation and perceived identity separately. Seeds aid comparison, but different runtimes can produce different audio. Preserve the reference and the manifests for each run.

Generated files stay under the ignored `runs/` directory. Follow the [data policy](../../docs/data-policy.md) before using external recordings or publishing samples.

## Test without model weights

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

The offline suite uses a test double for the speech renderer. It exercises reference reuse, manifest integrity, invalid inputs, audio checks, and overwrite protection. The real-model run is a separate integration test.
