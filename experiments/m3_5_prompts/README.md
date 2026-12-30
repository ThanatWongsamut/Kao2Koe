# M3.5 · Controlled Qwen-Image prompt experiments

[Aggregate results](results.json) · [Original protocol](https://github.com/ThanatWongsamut/Kao2Koe/commit/9aac072) · [Review sheets](review.py) · [Paired evaluator](evaluate.py) · [Tests](../../tests/test_prompt_controls.py)

## Decision

**Keep both corner instructions and test the shorter photo description on fresh seeds.** It cleared two marks without introducing any, but both changes came from seed 3302. Thirteen of 18 realistic portraits still had visible marks. Neither recovered portrait passed all four cue checks. Prompt wording alone remains unreliable for this checkpoint.

**Retain the silver bun and white streak rewrites for further tests.** Seven previously unclear targets became clear, all from these two edits. Two previously clear pixie cuts were lost. Across 48 matched cue tests, clear targets rose from 9 to 14, while full passes rose from 3 to 4. Keep the original pixie wording. Hold all generated images for review.

## Corner experiments

Each row below uses the same 18 realistic controls from six briefs. “Cleared” counts marked controls whose matched variant was clean. “Introduced” counts the reverse. Full passes require four clear cues, no mark and acceptable quality.

| Realistic prompt | Marks / 18 | Cleared | Introduced | Full passes / 18 | Marks by seed, 3301 / 3302 / 3303 |
|---|---:|---:|---:|---:|---:|
| M3.4 | 15 | — | — | 3 | 6 / 4 / 5 |
| Omit clean-edge wording | 17 | 0 | 2 | 1 | 6 / 5 / 6 |
| Omit negative overlay list | 16 | 1 | 2 | 2 | 6 / 5 / 5 |
| Omit both | 17 | 0 | 2 | 1 | 6 / 5 / 6 |
| Short photographic description | 13 | 2 | 0 | 3 | 6 / 2 / 5 |

With the negative list present, removing the positive phrase added two flags. Without that list it added one. Removing the negative list when the positive phrase remained added one flag on balance. Removing it when that phrase was already absent left the count unchanged. There is no evidence here for dropping either instruction.

The short alternative replaces only the style prefix with “Natural color portrait photograph of a fictional adult.” The two improvements came from different briefs. This comparison changes several photographic descriptors together, so it does not identify the effect of any single word. Seed 3301 was marked in every realistic corner test.

On the three previously affected **anime** briefs, dropping both instructions cleared none of the three existing marks and added one uncertain flag (3/9 to 4/9). Passes fell from 2/9 to 1/9. Treating uncertain marks as clean would give 3/9 for this arm and 15/18 and 16/18 for the realistic negative-only omission and double omission respectively. None would beat its control.

## Difficult attributes

Each cell shows the number of clear matches to the original target before and after a single rewrite, out of three seeds per style. The [exact text](design.py) preserves the other cue instructions. The two edits for brief 04 share control images and score different features.

| Target | Anime | Realistic | Main observation |
|---|---:|---:|---|
| Uniformly silver high bun | 3 → 3 | 0 → 3 | Describing the bun itself as a silver-white ball fixed the dark bun. All three realistic results remained marked. |
| Shaved eyebrow gap | 0 → 0 | 0 → 0 | No clear split through the eyebrow. Some marks appeared on the forehead instead. |
| Full white cheek beard | 3 → 3 | 0 → 0 | More hair along the jaw still left the cheeks exposed. |
| White moustache and bare chin | 0 → 0 | 0 → 0 | Chin hair persisted in both styles. |
| Rimless oval glasses | 0 → 0 | 0 → 0 | Lighter frames still had visible rims. One previously clear moustache also became partial. |
| Lilac pixie cut | 0 → 0 | 2 → 0 | Bobs persisted, and one anime head was clipped. |
| One white streak in the fringe | 0 → 2 | 1 → 3 | Specifying a broad stripe from roots to tips helped both styles. One improved anime head was clipped. |
| Ginger horseshoe moustache | 0 → 0 | 0 → 0 | Some ends hung past the jaw like cords. Two realistic outputs had major artifacts. |

The white streak produced the only additional full pass in these trials. The long drooping strips were graded partial because the requested horseshoe should follow the sides of the mouth to the jaw. Round or thin-rimmed glasses also counted as partial. These judgments are subjective.

### Reliability and limitations

- The 44 new trios comprise 129 changed portraits and three unchanged replays. All replay PNGs matched their M3.4 files byte for byte. All 132 new files passed plan, weights, dimensions, SHA-256, uniqueness and runtime checks. We also verified the 144 archived files and used 57 distinct controls.
- One AI reviewer (Codex) scored 186 shuffled corner patches and 186 shuffled portraits. The reviewer knew the original briefs and had seen the earlier study. Prompt arm and seed were hidden on the sheets. This is a repeat assessment by one reviewer. No independent human ratings were collected.
- Control mark judgments agreed with M3.4 on all 57 files. One of 228 cue grades changed from clear to partial on a plug earring. This reduced control passes from 9 to 8 across the 57 unique images. Tables use the shuffled reassessment throughout. Four of 129 changed portraits had uncertain marks. One of these was outside the corner experiment.
- Five changed portraits had a separate quality flag. These included two clipped heads, an eyebrow-like patch on the scalp and two severely distorted moustaches. The mark screen focuses on the lower-right corner and cannot determine the source of a mark or certify an image for use.
- We requested L4 or A100 through Colab. CLI allocation returned HTTP 503, so we used the Colab web interface for allocation and its CLI and Python library for execution and transfers. All generation used L4. After a disconnect we resumed the last seven trios on a second matching L4. The accepted trios took 24,642.44 seconds (6 h 51 min) to render, excluding transfers and setup. All 14 weight digests and recorded runtime fields matched M3.4.
- No new cast-wide pass rate or retrieval score was estimated. No marks were removed from images. No voices, model training or public image release were involved.

### Next test

Use fresh briefs and seeds to replicate the photo prefix result. Cross that prefix with the original and revised bun and streak prompts in separate experiments. Track marks, full passes and headroom before selecting candidates. Require independent visual review before voice pairing. These combinations remain untested.

## Protocol fixed before rendering

[Plan](design.py) · [M3.4 baseline](../m3_4_cast/README.md) · [CLI bundle](bundle.py)

The [M3.4 screen](../m3_4_cast/results.json) flagged lower-right marks in 65/72 realistic and 3/72 anime portraits. We test whether changing the prompt prevents these shapes at generation time. We also test eight difficult cues. We preserve original files. All subjects are fictional adults from the original briefs. No third-party photos, audio, generated inputs or training examples go to Colab.

**Controls.** Reuse the exact M3.4 image for each character, style and seed. Use the same Qwen-Image checkpoint and weight checks, BF16, 768 × 960, 30 steps, true CFG 4 and trios of seeds 3301–3303. Render one unchanged 01 realistic trio first as a replication check, excluded from comparisons. Report differences even if the replay fails to reproduce exactly. Score every generated candidate with no favorable seed selection.

| Question | Intervention | New images |
|---|---|---:|
| Are the corner instructions helpful? | On realistic 01, 03, 04, 12, 14 and 24 remove the positive clean-edge wording, the negative overlay terms, or both, completing a 2 × 2 design with the archived control | 54 |
| Does photographic wording matter? | Replace only the realistic style prefix with a short photographic description, keeping both corner instructions | 18 |
| Does dropping both terms help anime? | Test all three previously marked anime briefs, 15, 16 and 23, using all seeds | 9 |
| Can we recover difficult cues? | Rewrite just one cue per experiment, keeping both corner instructions and both style prefixes | 48 |
| Does the setup reproduce M3.4? | Unchanged 01 realistic | 3 |

The six realistic briefs include two with some unmarked seeds and four with all seeds marked. This is a challenge set. The anime sample was selected on earlier marks. Never pool the duplicated controls across arms or compare a subset rate directly to the entire cast. Seeds are repeated observations. Report descriptive counts and paired wins and losses, without significance claims.

### Review rules

1. Mix saved controls and new images. Shuffle lower-right patches under opaque labels before scoring. Inspect the original crop and a fixed contrast aid. Count visible badge-like outlines, glyphs or stamp-like patches even when illegible. Record uncertain marks separately and count them as flagged in the primary analysis. Do not infer origin. Compare new control readings with the old register.
2. For each attribute inspect both styles and use the **original** cue as the target. Mix the original and revised trios without showing the condition or seed. Grade clear, partial or missing. Check the other three cues and apply the M3.4 quality rule, including major age conflict, wrong style, extra subjects, clipped head, obvious distortion or other lettering. For corner experiments also check all four cues and quality. A portrait passes only if all four are clear, quality is acceptable and no mark is flagged.
3. For corner tests count paired changes from marked to clean and from clean to marked. For cue tests count changes into and out of clear status. Track other cues lost, quality flags, corner marks and full passes. Separate changes to the two cues of 04. A change worth replicating must improve the primary count without reducing full passes. Treat a cue change with new losses in other cues as a trade-off. Check whether benefits recur across seeds, characters or styles. Do not combine the best changes and report them as a tested recipe.

The preset [plan](design.py) has SHA-256 `9347ba698480a86cfd7246798e551ed770b88b10b471cccc5b07882f6023cd39`. No human validation or training is part of this experiment.

## Reproduce

Use Python 3.11 or later with `pip install -e '.[portraits]'` and the [M3.3 Colab prerequisites](../m3_3_portraits/README.md#reproduction). Run from the repository root. Use a fresh M3.5 directory and a complete M3.4 run with its private review. The repository contains no portraits. To repeat the study from scratch, generate and review [M3.4](../m3_4_cast/README.md#reproduce) first. A new reviewer may score it differently.

```sh
mkdir -p runs/m3.5
python -m experiments.m3_5_prompts.bundle setup > runs/m3.5/setup.py
python -m experiments.m3_5_prompts.bundle render > runs/m3.5/render.py
colab new -s kao35 --gpu L4
colab sessions
colab exec -s kao35 --timeout 14400 -f runs/m3.5/setup.py
colab exec -s kao35 --timeout 43200 -f runs/m3.5/render.py
```

Copy completed trios as they arrive. The following command skips local files and stops when the next trio is unavailable. Repeat until all 44 have transferred. If a live log drops, check the assignment and remote ZIPs before retrying. If a VM is lost, repeat setup on a matching VM, then generate a replacement cell using `render --start-panel lenses-12-realistic` with the actual first missing panel. On the same VM the runner skips complete ZIPs. The complete plan digest stays unchanged.

```sh
python -c 'from experiments.m3_5_prompts.bundle import PANELS; print(*PANELS, sep="\n")' |
while read -r panel; do
  dest="runs/m3.5/$panel.zip"
  if [ ! -f "$dest" ]; then
    colab download -s kao35 "content/pilot35/$panel.zip" "$dest.part" || exit 1
    mv "$dest.part" "$dest" || exit 1
  fi
done
python -c "from pathlib import Path; from experiments.m3_5_prompts import design; from experiments.m3_3_portraits.evaluate import unpack; print(len(unpack(Path('runs/m3.5'), design)[1]))" && colab stop -s kao35
colab sessions
python -m experiments.m3_5_prompts.review runs/m3.4 runs/m3.5
```

Stop a discarded VM promptly. Colab charges for allocated time. The review command creates `runs/m3.5/blind/review.json` once. Record the reviewer, then grade the numbered patches in order with `Y`, `N` or `?`. The upper tile shows the unmodified lower-right 96 × 48 pixels at double size. The lower tile boosts local contrast to help see faint shapes. Enter the four cue grades in [original order](../m3_4_cast/design.py) as a four-character string of Y, P and N and set the quality boolean on each portrait. Keep the mapping private until the form is complete.

```sh
python -m experiments.m3_5_prompts.evaluate runs/m3.4 runs/m3.5 > runs/m3.5/measured.json
python -m experiments.m3_5_prompts.gallery runs/m3.4 runs/m3.5 runs/m3.5/compare
python -m unittest discover -s tests
```

The self-contained viewer includes compressed portrait previews and lossless corner crops. The ZIP contains the 132 new PNGs, 57 controls, panel metadata, prompt plans and private ratings. Use a new output name for each export.
