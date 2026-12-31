# M3.6 · Qwen-Image-2512 versus Qwen-Image

[Aggregate results](results.json) · [Plan recorded before rendering](https://github.com/ThanatWongsamut/Kao2Koe/commit/a29c35d) · [Paired evaluator](evaluate.py) · [Tests](../../tests/test_checkpoint.py)

## Decision

**Use Qwen-Image-2512 for the next portrait pilot, with manual review.** On the 186 matched cases, full passes rose from **20 (10.8%) to 74 (39.8%)**. Of these pairs, 59 gained a pass and five lost one. Nine of the 12 briefs had more passes, three tied and none had fewer. The largest change was in realistic portraits. The new model still failed 112 cases and produced more separate quality problems.

| Matched subset | Cases | Original passes | 2512 passes | Gained / lost | Corner flags, original → 2512 | Quality failures, original → 2512 |
|---|---:|---:|---:|---:|---:|---:|
| All | 186 | 20 | 74 | 59 / 5 | 116 → 0 | 5 → 17 |
| Realistic | 123 | 10 | 55 | 47 / 2 | 108 → 0 | 3 → 10 |
| Anime | 63 | 10 | 19 | 12 / 3 | 8 → 0 | 2 → 7 |
| Unchanged control prompts | 57 | 8 | 23 | 16 / 1 | 26 → 0 | 0 → 3 |
| Targeted rewrites | 48 | 4 | 14 | 12 / 2 | 23 → 0 | 4 → 8 |

Rows overlap. A pass requires all four requested cues, no corner flag and acceptable quality. The M3.5 baseline includes each original control once, using its shuffled reassessment. For seeds 3301, 3302 and 3303, passes rose from 3 to 22, 11 to 29 and 6 to 23 respectively, each out of 62.

## What changed

**Corner marks.** The reviewer found no visible or uncertain marks in the inspected lower-right patches from 2512. On the original checkpoint, the realistic arms dropping the positive phrase, negative list or both had 17, 16 and 17 flags respectively out of 18 each. The short photo prefix had 13/18. The anime double omission had 4/9. Every one of those arms had zero flags on 2512, so this test cannot distinguish the effectiveness of the different corner instructions on the new release. This inspection cannot certify an image as watermark-free or establish the origin of an artifact.

**Sensitivity.** Counting uncertain marks as clean gives 24 versus 74 passes. In an additional analysis ignoring all corner flags, the original reached 50 passes and 2512 reached 74 (37 gained, 13 lost). Thus 30 of the 54 net additional passes depend on the corner rule. Across all 744 cue judgments per release, clear cues rose from 574 to 595. The number of portraits with all four cues rose from 51 to 78 before checking quality and marks.

**Difficult cues.** The table compares the same rewritten prompts across releases, with three seeds per cell. M3.5 instead compared rewrites against the earlier wording on a single checkpoint.

| Target | Anime, original → 2512 | Realistic, original → 2512 |
|---|---:|---:|
| Silver high bun | 3 → 3 | 3 → 3 |
| Eyebrow gap | 0 → 0 | 0 → 0 |
| Dense white beard covering both cheeks | 3 → 0 | 0 → 0 |
| White moustache and bare chin | 0 → 0 | 0 → 2 |
| Rimless oval lenses | 0 → 0 | 0 → 0 |
| Lilac pixie cut | 0 → 0 | 0 → 3 |
| One white streak | 2 → 3 | 3 → 2 |
| Ginger horseshoe moustache | 0 → 0 | 0 → 0 |

Clear targets rose from 14 to 16 of 48, with six gains, four losses and six losses on other cues. The realistic pixie cut improved most. The anime beard often left the cheeks exposed. A beard along the jaw alone counted as partial. The lens rewrite still produced apparent rims, even though other prompts for the same brief produced convincing rimless glasses. The moustache often became a handlebar or hung well past the jaw.

**Quality.** Of 17 new quality flags, nine involved a conspicuous strip of hair on an otherwise bald scalp, five involved clipped hair and three involved distorted moustaches. Quality failures were concentrated on seed 3303 (10 of 17). The counts include repeated variants of the same brief. Next, test new briefs and seeds with extra headroom and simpler descriptions for facial hair. Keep the original corner instructions for comparability. Compare the checkpoints on the same GPU with independent reviewers before expanding to voice pairing.

## Execution and limits

- All 62 new trios passed the weight, plan, file hash, format, uniqueness and runtime checks. The local evaluator also verified the archived M3.4 and M3.5 panels. No marks were edited. No weights, individual ratings or portraits are published.
- Colab allocated an A100 through its web interface after CLI allocation failed. The CLI ran generation and its library transferred finished batches even after a log disconnect. Rendering took 8,416.33 seconds (about 2 h 20 min), excluding setup and transfer. The runtime was released after validation.
- Original runs used an L4 with 35 transformer blocks offloaded to CPU. The A100 used eight. Recorded package versions, Python and BF16 matched. Hardware and offload changes can affect numerical results, so attribute the outcome to these runs of the two releases. This is not a speed benchmark.
- One AI reviewer (Codex) knew the checkpoint and scored shuffled sheets without seed or variant labels. Original ratings were frozen. Additional full-resolution crops helped assess faint freckles, lens edges and hair clipping. Borderline grades can vary between reviews. A human assessment with checkpoint labels hidden remains outstanding.
- The 12 selected briefs are unevenly represented, with more realistic cases and repeated seeds. Results do not estimate performance on new characters or across the entire cast. No audio was generated, no training pairs were approved and no model was trained.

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

## Reproduction

Check both Hub revisions and the raw 2512 card without downloading weights. Run from the repository root.

```sh
mkdir -p runs/m3.6
hub=https://huggingface.co
old=75e0b4be04f60ec59a75f475837eced720f823b6
new=25468b98e3276ca6700de15c6628e51b7de54a26
curl -fsSL "$hub/api/models/Qwen/Qwen-Image/revision/$old?blobs=true" -o runs/m3.6/old.json
curl -fsSL "$hub/api/models/Qwen/Qwen-Image-2512/revision/$new?blobs=true" -o runs/m3.6/new.json
curl -fsSL "$hub/Qwen/Qwen-Image-2512/raw/$new/README.md" -o runs/m3.6/card.md
python -m experiments.m3_6_checkpoint.release runs/m3.6/old.json runs/m3.6/new.json runs/m3.6/card.md
```

The [metadata check](release.py) compares the card digest, Hub license declarations, revision IDs and both 14-shard manifests. Read the terms separately. To recreate the baseline, follow [M3.4](../m3_4_cast/README.md) and [M3.5](../m3_5_prompts/README.md). Keep the original local panel archives and the completed M3.5 review form. New reviewers can reproduce the procedure but may disagree on ratings.

Use a fresh Colab GPU with an authenticated CLI and sufficient compute units. Verify the assigned GPU before setup. Each generated cell runs in a fresh Python subprocess. Only the generation code, hashes and synthetic prompts are needed remotely.

```sh
python -m experiments.m3_6_checkpoint.bundle setup > runs/m3.6/setup.py
python -m experiments.m3_6_checkpoint.bundle render > runs/m3.6/render.py
colab new -s kao36 --gpu A100
colab sessions
colab exec -s kao36 --timeout 14400 -f runs/m3.6/setup.py
colab exec -s kao36 --timeout 43200 -f runs/m3.6/render.py
```

Save completed trios during the run. Repeat the download loop until all 62 are present. If a VM expires, prepare a matching one and regenerate the render cell with `--start-panel` followed by the first missing panel name. On the same VM the renderer skips completed archives. Validate locally with Pillow and NumPy and release the runtime promptly.

```sh
python -c 'from experiments.m3_6_checkpoint.bundle import PANELS; print(*PANELS, sep="\n")' |
while read -r panel; do
  dest="runs/m3.6/$panel.zip"
  if [ ! -f "$dest" ]; then
    colab download -s kao36 "content/pilot36/$panel.zip" "$dest.part" || exit 1
    mv "$dest.part" "$dest" || exit 1
  fi
done
python -c "from pathlib import Path; from experiments.m3_6_checkpoint.review import load; print(len(load(Path('runs/m3.6'))[0]))" && colab stop -s kao36
colab sessions
python -m experiments.m3_6_checkpoint.review runs/m3.6
```

Complete `runs/m3.6/blind/review.json` once. Enter a reviewer label, mark each numbered corner Y, N or ? and grade the four [brief cues](../m3_4_cast/design.py) in order using Y, P or N. Set each quality flag to true or false. The [M3.5 scoring method](../m3_5_prompts/README.md) uses an enlarged original crop above a fixed contrast aid. Check the portraits separately for errors. The local viewer embeds reduced previews and lossless crops. Use a fresh filename.

```sh
python -m experiments.m3_6_checkpoint.evaluate runs/m3.4 runs/m3.5 runs/m3.6 > runs/m3.6/measured.json
python -m experiments.m3_6_checkpoint.gallery runs/m3.4 runs/m3.5 runs/m3.6 runs/m3.6/compare.html
python -m experiments.m3_6_checkpoint.archive runs/m3.4 runs/m3.5 runs/m3.6 runs/m3.6/compare.zip
python -m unittest discover -s tests
```
