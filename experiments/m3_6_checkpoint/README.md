# M3.6 · Qwen-Image-2512 versus Qwen-Image

## Release and license check

The official [pinned model card](https://huggingface.co/Qwen/Qwen-Image-2512/blob/25468b98e3276ca6700de15c6628e51b7de54a26/README.md) declares **Apache-2.0**. The [release tree](https://huggingface.co/Qwen/Qwen-Image-2512/tree/25468b98e3276ca6700de15c6628e51b7de54a26) has no standalone LICENSE or NOTICE file. We checked the raw card and Hub metadata and found no separate output-use restriction in this release. [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) permits running the model for this research. When redistributing the covered work or derivatives, supply the license, mark modified files and preserve applicable notices, including relevant NOTICE attributions if present.

This assessment covers the self-run checkpoint. It does not establish ownership or clearance of a generated portrait, a character or a voice. Review outputs, rights and service terms separately before training or releasing data. This repository distributes neither model weights nor the portraits.

The original [Qwen-Image release](https://huggingface.co/Qwen/Qwen-Image/blob/75e0b4be04f60ec59a75f475837eced720f823b6/LICENSE) includes an Apache 2.0 license file. The five text-encoder and VAE weight hashes match. All nine transformer hashes differ. We use each release's native Diffusers files, including its configuration metadata. The scheduler settings match apart from a library version field. This compares the two released pipelines under fixed inference settings.

## Comparison plan fixed before generation

Use the [M3.5 protocol](../m3_5_prompts/README.md) and its 12 fictional adult briefs. Reuse the verified originals. Match 57 distinct archived controls and 129 prompt variants. Count the unchanged three-image replay only once via the matching control. Render all 62 trios on the new checkpoint. Every comparison uses the exact positive and negative prompts, seed (3301, 3302 or 3303), BF16 precision, 768 × 960 size, 30 steps and true CFG 4. The 2512 model card illustrates 50 steps. This test prioritizes comparability with M3.5.

Primary outcome is the paired change in full visual passes across all 186 cases. Require four clear original cues, no visible or uncertain corner mark and no quality failure per M3.5. Report gains and losses separately. Compare corner flags by style, seed and instruction, grade the 48 targeted cues, and check quality failures. Also report the 57 controls separately, since the full prompt mix repeats some characters more often. These are descriptive tests on a selected challenge set. They cannot establish preference, exact identity or suitability for training.

Use the frozen shuffled M3.5 ratings for the original checkpoint. Shuffle the new portraits within brief and style and shuffle lower-right crops separately. Use the same inspection method. Hide seed and variant labels. The reviewer knows a new checkpoint is being tested. Preserve every original. Do not select seeds, remove marks or adjust prompts after seeing results.

[Design](design.py) · [Weight digests](weights.json) · [Colab CLI bundle](bundle.py)

Plan SHA-256 is `93de9264c4f327f6a5f7f80e2781f518752cc30a450d241b5e76c6f448b91e90`. Card SHA-256 is `db371596007403d9588e0d78d9798ecafa59bf7772fbdc12952e581b1562920b`.
