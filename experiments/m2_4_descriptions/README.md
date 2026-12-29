# M2.4 · Image-to-voice description baseline

[Ranking code](../../src/kao2koe/descriptions.py) · [Voice directions and scripts](bank.json) · [Measured rankings](results.json) · [Tests](../../tests/test_descriptions.py)

Given the selected [M2.3 views](../m2_3_siglip/README.md), propose three written voices for an original character. Each direction has a Thai, English and Japanese VoxCPM2 prompt. The ranking uses no names, language assignments, creator notes, reference audio or listener judgments.

## What the baseline does

1. **Encode written cues.** The bank contains 12 hand-authored voice directions. Each pairs a vocal description with two visual phrases about expression, design, clothing or color. We use the text encoder from the [same frozen SigLIP 2 checkpoint](https://huggingface.co/google/siglip2-base-patch16-512/tree/a89f5c5093f902bf39d3cd4d81d2c09867f0724b) as the image encoder. Lowercase phrases are padded to 64 tokens. Cache the 24 unit-length, 768-dimensional pooled text vectors.
2. **Rank options.** Score each direction by the mean cosine similarity over both visual phrases and every selected image vector. Weight views equally. Keep the highest-scoring low, middle and high register, then order these three by score. Break exact ties by direction ID. The register constraint is a diversity heuristic. It can exclude a closely matched alternative.
3. **Format speech.** Keep each written voice direction fixed across languages. Add language and recording guidance, enclose the description in parentheses and append the same neutral line for all candidates in that language. This follows [VoxCPM2 voice design](https://huggingface.co/openbmb/VoxCPM2#voice-design).

For example, the combined geometric case ranked Chime first. Its English target text is ready to pass to the existing renderer.

```text
(A higher-register adult voice with a bell-like clarity, crisp consonants and calm, regular pacing. Speaking natural English. Clean studio recording.)I left the keys on the table by the door.
```

The visual-to-vocal associations are creative choices we can inspect and replace. SigLIP scores the visual phrases. It has no evidence that an actual person sounds this way. The system retrieves written directions and does not train an adapter or generate free-form text.

## What happened

Ten input cases produced **90 prompt entries** across three directions and three languages. Repeated choices are counted each time. The first six cases cover four M2.2 examples, including separate portrait, sheet and combined selections of the paired example. The [four robot icons](probes.py) were added after seeing the first results to probe sensitivity with the same bank.

| Test | Observation |
|---|---|
| Original six cases | Chime ranked first in all six. Changing from portrait to sheet to combined on the paired example left the top three unchanged |
| Four robot icons | Pulse, Breeze, Chime and Chime ranked first, respectively. All four ordered shortlists differed |
| M2.3 replay | Repeating the six cases gave byte-identical JSON. Single-image inference and separate condition caches gave the same ordered choices |
| Coverage | Chime led 8/10 cases. Three of twelve directions ever ranked first |

This concentration deserves further testing. Colors, pose and clothing can dominate the cues, and the icons change several properties together. The results establish that different pixels can change the shortlist. They cannot establish casting quality or an advantage from extra views. No M2.1 portraits were used.

### VoxCPM2 integration check

We rendered only the combined example's leading direction, once per language at seed 42, CFG 2.0, ten steps, CPU and 48 kHz. The three independent voice-design calls used no reference WAV. They do not test identity retention. The [smoke test](smoke.py) refuses development records. Audio stays local.

| Language | Duration | Raw RMS (dBFS) | Unprompted Whisper small and medium |
|---|---:|---:|---|
| Thai | 2.88 s | −18.91 | Both detected Thai and differed from the intended opening วางกุญแจ |
| English | 2.72 s | −20.15 | Both matched the words, with different punctuation |
| Japanese | 3.52 s | −33.30 | Both matched the text apart from punctuation. This take is quieter |

We detected language separately, then decoded with the intended language and no text hint. The Thai opening needs a native listener. The recognizers disagree with each other too. No take was replaced. M2.5 covers actual candidate generation for eligible characters.

## Reproduce locally

Run the [M2.3 example](../m2_3_siglip/README.md#reproduce-the-run) through the first batched `all` extraction. From the repository root, use Python 3.12 and fresh output paths. The one-time phrase build downloads the pinned tokenizer and about 1.13 GB of text weights into memory. The builder checks the entire upstream SHA-256 by combining that prefix with the original M2.3 vision payload. Only the phrase cache is retained. Subsequent ranking is offline and needs only the portraits extra and the cache. Rebuild after any change to `bank.json`.

```sh
python -m pip install -e '.[vision]'
python experiments/m2_4_descriptions/build_bank.py --model models/siglip2-base-512 \
    --out models/m2.4/phrases.npz
python -m kao2koe.descriptions --inputs runs/m2.2/example/input.json \
    --views runs/m2.2/views --cache runs/m2.3/all \
    --phrases models/m2.4/phrases.npz --out runs/m2.4/descriptions.json
```

Each case records the selected visual rows and roles, all 12 scores and the three choices with their cues, component scores, voice text and render-ready prompts. For example, read `cases[0].choices[0].prompts.th` for a Thai target. Preserve the raw scores when using another bank. Scores are relative similarities, with no calibrated acceptance threshold.

To run the additional geometric probes and summarize both runs, use the following commands.

```sh
base=runs/m2.4/probes
python experiments/m2_4_descriptions/probes.py "$base/input"
python -m kao2koe.preprocess "$base/input/input.json" --out "$base/views"
python -m kao2koe.features --inputs "$base/input/input.json" --views "$base/views" \
    --model models/siglip2-base-512 --out "$base/features" --condition portrait
python -m kao2koe.descriptions --inputs "$base/input/input.json" --views "$base/views" \
    --cache "$base/features" --phrases models/m2.4/phrases.npz --out "$base/descriptions.json"
python experiments/m2_4_descriptions/check.py runs/m2.4/descriptions.json "$base/descriptions.json"
python -m unittest discover -s tests
```

Optional speech and transcript checks use the pinned M1 renderer and Whisper models. Add `--offline` to the smoke command when VoxCPM2 is already cached. The audit uses Apple silicon and requires the Apple and similarity extras plus the two local Whisper checkpoints.

```sh
python -m pip install -e '.[portraits,voxcpm]'
python experiments/m2_4_descriptions/smoke.py runs/m2.4/descriptions.json --out runs/m2.4/smoke
python -m pip install -e '.[apple,similarity]'
python experiments/m2_4_descriptions/audit.py runs/m2.4/smoke \
    --small ~/.cache/whisper/small.pt --medium ~/.cache/whisper/medium.pt
```

## Development inputs

Use the original M2.2 inputs and views, the M2.3 cache and the exact M2.3 `--rights` file. The command rechecks source and feature grants, view selections and hashes. Supply an additional private `--review` document covering every selected asset. If only the portrait is approved, build a portrait-only cache first. This example is intentionally on hold.

```json
{
  "features_sha256": "<SHA-256 of the M2.3 manifest.json>",
  "assets": {
    "art_01": {
      "voice_description": "hold",
      "h3_derived": null,
      "valid_through": "YYYY-MM-DD"
    }
  }
}
```

After verifying active permission in the private register, use `approved`, an explicit false H3 flag and an inclusive UTC review date. The code checks declarations. Follow the [data policy](../../docs/data-policy.md) for evidence, expiry and withdrawals. Keep derived descriptions private. Description approval alone grants no permission to synthesize, collect ratings, train or publish. Only project test patterns belong in the fixture split.
