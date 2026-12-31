# M3.8 · Paired portraits for voice auditions

[Aggregate results](results.json) · [Original plan](https://github.com/ThanatWongsamut/Kao2Koe/commit/587d303) · [Review](review.py) · [Evaluation](evaluate.py) · [Tests](../../tests/test_cast_2512.py)

## Casting decision

**Start human review with 12 pairs.** Of 24 characters, 14 qualified for a private audition and 12 of those also matched on center crops. Review the remaining two shortlisted pairs for reliance on costume or other context. Hold ten pairs for revision. No voice has been assigned or tested.

| Check in order | Remaining | Reason for holding a pair |
|---|---:|---|
| Best available portrait in both styles | 24 | All briefs have two selections |
| Both portraits meet their written cues and quality rules | 15 | Nine miss at least one cue |
| Both designs plausibly convey the same role | 14 | One additional pair differs in apparent age |
| Whole portraits retrieve each other in both directions | 14 | No additional failures |
| Optional stricter check on center crops | 12 | Two shortlisted pairs need a closer look |

Across all 24 pairs, the reviewer found 17 visually coherent. Three of those still missed an explicit requirement in at least one portrait. Keep the original briefs as the source of voice direction. A useful next test is to audition the same voice candidates against each style separately and see whether listeners choose the same voice. Keep both views and every seed of a character together in any future data split.

## Visual review

| Same 24 briefs and seeds | [M3.4](../m3_4_cast/README.md) | M3.8 |
|---|---:|---:|
| Clear / partial / missing cues | 498 / 72 / 6 | 513 / 55 / 8 |
| Portraits with four clear cues | 77/144 | 88/144 |
| Visible lower-right marks | 68/144 | 0/144 |
| Quality flags | 6/144 | 3/144 |
| Anime portraits passing | 33/72 | 40/72 |
| Realistic portraits passing | 6/72 | 48/72 |
| Selected portraits passing | 17/48 | 36/48 |
| Pairs passing if marks are ignored | 10/24 | 15/24 |
| Pairs passing all portrait checks | 5/24 | 15/24 |

The largest gain came in the realistic portraits. Even ignoring lower-right marks in both runs, five more briefs had a usable candidate in each style. With just one seed, 10, 13 and 10 pairs passed at 3301, 3302 and 3303 respectively. Selecting each style independently from three seeds yielded 15. The tie rule favored 3303, which accounts for 38 of 48 selections.

One AI reviewer (Codex) inspected the 144 portraits by brief and seed, including enlarged lower-right corners with a contrast aid. The reviewer then compared the selected pairs before running retrieval. This was an unblinded judgment. A small mark can escape inspection. Exact age and the intended expression can be ambiguous even when all four cues are present.

The remaining problems matter for casting. Short anime hairstyles often grew longer, a white lock could look like a highlight, and distinctive moustaches tended to become conventional shapes. Attempts at a shaved eyebrow notch sometimes produced misplaced strips of hair. One otherwise passing pair conveyed sufficiently different ages to make a single voice direction uncertain. Review apparent age against the written role before recording.

## Can SigLIP 2 find the matching character?

Each query ranks 24 other-style candidates by cosine similarity. In the first two rows each candidate is the normalized mean of three or two unit embeddings. The second row excludes the query seed from every mean. The remaining rows use one image per style per character. The last row counts only pairs that matched from anime to realistic and back. Ties fail.

| Top choice correct | M3.4 whole | M3.8 whole | M3.4 center | M3.8 center |
|---|---:|---:|---:|---:|
| All candidates | 143/144 | 137/144 | 137/144 | 131/144 |
| Matching seed excluded | 142/144 | 138/144 | 136/144 | 130/144 |
| Seed 3301 | 48/48 | 45/48 | 47/48 | 42/48 |
| Seed 3302 | 46/48 | 46/48 | 46/48 | 45/48 |
| Seed 3303 | 48/48 | 46/48 | 44/48 | 42/48 |
| Selected portraits | 48/48 | 46/48 | 42/48 | 44/48 |
| Selected pairs matching both ways | 24/24 | 22/24 | 18/24 | 20/24 |

Full-frame retrieval declined despite better visual pass rates. Both whole-frame misses were anime queries from pairs already on hold. All 15 pairs passing individual portrait review matched both ways on whole frames, including the pair with an age concern. On selected crops the encoder found 23/24 from anime and 21/24 from realistic. Cropping to the central 384 × 384 pixels changes scale and retains some hair and accessories. It cannot verify facial identity or predict voice fit. M3.4 did not run the new pair-consistency review, so the comparable visual counts are 5 and 15.

## Execution

The new 29 batches took 16,245.25 seconds (4 h 31 min) of rendering on a Colab L4 with 35 blocks offloaded to the CPU. The 57 reused images came from A100 runs with eight blocks offloaded. All three sources matched on the weight manifest, precision and recorded software versions. The validator checked file digests, PNG format and dimensions and found 144 distinct pixel arrays. The GPU was released after transfer and verification. The [frozen encoder](../../src/kao2koe/siglip.py) ran on CPU. Reusing earlier controls saved generation time but makes this a mixed-hardware development set.

## Plan fixed before rendering

Build 144 candidates for the 24 original adult [character briefs](../m3_4_cast/design.py), with three seeds per style (3301, 3302 and 3303). Use the [M3.7 TV anime direction](../m3_7_anime/README.md) and the standard M3.6 photographic direction. Preserve the four original cues for every character. Exclude targeted edits and corner omissions. Use the [pinned Qwen-Image-2512 release](../m3_6_checkpoint/README.md#release-and-license-check), 768 × 960, BF16, 30 steps and true CFG 4.

The [plan](design.py) maps each candidate to its source. Reuse only exact matches on style, positive and negative prompts and seed from the standard 2512 runs. M3.6 supplies 27 realistic portraits, M3.7 supplies 30 anime portraits and M3.8 generates the remaining 87. Recheck hashes and grade all candidates together. The plan SHA-256 is `3050f54520a9edb56e7153c78d061980fca1172dcdaa76c55916ebe190b7b436`.

### Visual screen for a private casting pilot

1. Apply the [M3.4 review and selection rules](../m3_4_cast/README.md). Check the original four cues, lower-right marks, framing, adult age consistency and visible defects. A portrait passes with four clear cues and no flags. Rank the three candidates per style independently, breaking exact ties by higher seed. Select before looking at embedding results. Always show a best available pair, even if it fails.
2. Inspect each chosen pair side by side. Record whether the designs plausibly depict the same fictional role, including broad age, hair, accessories and expression. A conflicting or uncertain pair stays on hold. Require both portraits to pass individually as well.
3. Use the frozen SigLIP 2 encoder to retrieve each chosen portrait from all 24 portraits in the other style. Shortlist only pairs that pass visual review and rank first in both directions on the full image. Report a stricter subset also matching both ways on center crops. Crop disagreements flag possible reliance on wardrobe or background. They do not prove the cause.
4. Report fixed-seed, all-candidate and seed-excluded results alongside selected pairs. Compare with M3.4 descriptively. This study changes the checkpoint, anime prompt and hardware together. The 24 development briefs have been seen before.

A shortlist suggests candidates for a private voice audition. Human review of the designs, separate permissions and listening tests are still needed before using image–voice pairs for training. No voice generation, pairing labels or training are part of this screen.

## Reproduce the pilot

Use the private batch archives from [M3.6](../m3_6_checkpoint/README.md) and [M3.7](../m3_7_anime/README.md) in `runs/m3.6` and `runs/m3.7`. The validator checks both complete runs before taking the matching trios. Only the code, fictional briefs, prompts and weight manifest go to Colab. Run the review and encoder locally with the project's `vision` dependencies.

Use the project's portrait dependencies and authenticated Colab CLI. Check the assignment before downloading weights. An allocated GPU uses compute units even during setup.

```sh
mkdir -p runs/m3.8
python -m experiments.m3_8_pairs.bundle setup > runs/m3.8/setup.py
python -m experiments.m3_8_pairs.bundle render > runs/m3.8/render.py
colab new -s kao38 --gpu L4
colab sessions
colab exec -s kao38 --timeout 14400 -f runs/m3.8/setup.py
colab exec -s kao38 --timeout 43200 -f runs/m3.8/render.py
```

Transfer completed batches as they finish. Repeat the loop if the next batch is still running. If logs disconnect, check remote files before retrying. A replacement runtime needs the same configuration and setup. Use `render --start-panel` with the first missing panel name to resume.

```sh
python -c 'from experiments.m3_8_pairs.bundle import PANELS; print(*PANELS, sep="\n")' |
while read -r panel; do
  dest="runs/m3.8/$panel.zip"
  if [ ! -f "$dest" ]; then
    colab download -s kao38 "content/pilot38/$panel.zip" "$dest.part" || exit 1
    mv "$dest.part" "$dest" || exit 1
  fi
done
python -c "from pathlib import Path; from experiments.m3_8_pairs import design; from experiments.m3_3_portraits.evaluate import unpack; print(len(unpack(Path('runs/m3.8'), design)[1]))" && colab stop -s kao38
colab sessions
python -m experiments.m3_8_pairs.review candidates runs
```

Review the numbered sheets in `runs/m3.8` with the [briefs](../m3_4_cast/design.py). The anime row is above the realistic row. Seeds increase left to right. Lower-right patches appear in the same order in the corner sheets, with a contrast aid below each original patch. In `review.json`, set `reviewer` and enter four grades per image in brief order (`Y` clear, `P` partial, `N` absent). Fill both boolean flags. Keep the filenames, plan and hashes unchanged.

Run `python -m experiments.m3_8_pairs.review pairs runs` to produce six sheets of selected pairs. In `pairs.json` set `coherent` to true or false and add a short `note` per pair. Complete this review before running retrieval. Forms and exports require unused filenames.

```sh
# If needed, fetch the pinned vision encoder once.
test -d models/siglip2-base-512 || python -m kao2koe.siglip --out models/siglip2-base-512
python -m experiments.m3_8_pairs.evaluate runs models/siglip2-base-512 > runs/m3.8/measured.json
python -m experiments.m3_8_pairs.gallery runs runs/m3.8/compare
python -m unittest discover -s tests
```

Only the aggregate JSON is intended for publication. The [gallery builder](gallery.py) writes an offline HTML viewer with JPEG previews, a PNG overview and a ZIP with all original PNGs, prompts, metadata and decisions. Keep these exports, the source archives, review sheets and individual notes private.
