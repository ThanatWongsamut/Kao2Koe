# M3.3 · Qwen-Image portrait pilot

[Original briefs and settings](pilot.py) · [Model file digests](weights.json) · [Runner](render.py) · [Evaluation](evaluate.py) · [Offline gallery](gallery.py) · [Tests](../../tests/test_portrait_pilot.py)

## Outcome

**Use Qwen-Image to draft candidates, then review each portrait before pairing.** All 24 images were distinct, readable RGB PNGs in the requested style. All four briefs were easy to distinguish across styles. Fine details and apparent age varied, and 7 of 12 realistic portraits had a faint badge-like mark near the lower right. Only 12 of 24 portraits cleared both the four-cue and corner checks. None entered training.

[Machine measurements](results.json) cover one unquantized BF16 run on a Colab NVIDIA L4 with 22 GiB of GPU memory and 52 GiB of host RAM. All 14 weight digests matched. The runner kept 35 of 60 image transformer blocks in host memory between uses. Eight batches took 4,477.30 seconds (74.6 minutes) for generation alone. Setup, the 57.7 GB download, integrity checks and transfers took additional time. No retries or seed selection entered the results.

### Cross-style retrieval

| SigLIP 2 view | Correct brief | Matching seed excluded | Same brief, mean cosine | Other briefs, mean cosine |
|---|---:|---:|---:|---:|
| Whole portrait | 24/24 | 24/24 | 0.86155 | 0.67756 |
| Central crop | 24/24 | 24/24 | 0.81681 | 0.64531 |

The two directions each scored 12/12. The intended pairing ranked first among the 24 possible group assignments for each view. In both rows the means summarize 36 matched and 108 unmatched cross-style pairs. Whole-portrait similarity between different seeds within the same brief and style averaged 0.99023 for anime and 0.98441 for realistic. The seeds offer little visual variety in this feature space. Counting them as independent characters would inflate the sample size.

### Visual review

One AI reviewer (Codex) inspected every portrait, including enlarged corner and eyebrow details. Counts are descriptive judgments. Each cell below covers three seeds. A clear cue requires the named feature, a partial cue has a visible discrepancy, and a missing cue includes features too ambiguous to identify. The count of four clear cues ignores other instructions such as expression. A mark is a visible badge-like patch, regardless of whether any letters can be read. Its source is unknown.

| Brief | Style | Clear / partial / missing cues | Four clear | Corner mark | Four clear and unmarked |
|---|---|---:|---:|---:|---:|
| 01 | Anime | 12 / 0 / 0 | 3 | 0 | 3 |
| 01 | Realistic | 12 / 0 / 0 | 3 | 1 | 2 |
| 02 | Anime | 12 / 0 / 0 | 3 | 0 | 3 |
| 02 | Realistic | 12 / 0 / 0 | 3 | 2 | 1 |
| 03 | Anime | 12 / 0 / 0 | 3 | 0 | 3 |
| 03 | Realistic | 9 / 3 / 0 | 0 | 1 | 0 |
| 04 | Anime | 9 / 0 / 3 | 0 | 0 | 0 |
| 04 | Realistic | 6 / 3 / 3 | 0 | 3 | 0 |
| **Total** | **24 images** | **84 / 6 / 6** | **15** | **7** | **12** |

- **01.** The star moved between sides. The anime face read younger than its realistic counterpart. One realistic smile showed teeth despite a closed-mouth direction.
- **02.** The curls, glasses, earring and hoodie carried across styles. The realistic trio read older. Stubble and head angle varied.
- **03.** The silver hair ended in a much darker bun in all realistic portraits. Rounded rectangular frames and wine-plum sweaters counted as matches. Anime poses changed little.
- **04.** All six showed a bald crown with side hair and a broader smile than requested. No distinct eyebrow notch was visible. The realistic trio had white chin beards with little cheek coverage in place of the full beard.

All 24 had one subject and a complete head. Some had minimal headroom or turned shoulders. No major facial distortion, clearly legible caption or unmistakable named-character likeness stood out. No identity search or human likeness clearance was performed. The faint marks occurred in 4/4, 2/4 and 1/4 realistic portraits for seeds 3301, 3302 and 3303, respectively, and 0/12 anime portraits. Four briefs cannot establish a seed effect. Preserve the originals and flag questionable outputs for review.

**Decision for the next pilot.** Requiring four clear cues and no visible mark leaves only 2 of 4 briefs with a candidate in both styles. Test more explicit beard, bun, age and framing directions on the misses. Include lookalike distractors with similar clothes and age, then ask independent reviewers to match pairs without seeing prompts. Before scaling to 24 roles, check concept and speech permissions and collect separate voice-fit judgments. Keep all views and seeds of a role in one split.

## Design

Can the same written visual brief produce recognizable anime and realistic portraits? This experiment uses four original fictional adults. All character descriptions are project-authored. The run sends only the pilot scripts, four prompts in two styles and public checkpoint identifiers to Colab. It uses no creator uploads, M2 assets, AItuber inputs, voice labels, external image service or H3-Image outputs.

| Brief | Age | Four visible cues |
|---|---:|---|
| 01 | 27 | Copper bob with bangs, freckles, gold star hair clip, teal jacket |
| 02 | 32 | Short black curls, round black glasses, silver hoop earring, mustard hoodie |
| 03 | 63 | Silver bun, red rectangular glasses, pearl studs, plum turtleneck |
| 04 | 68 | Bald head, full white beard, eyebrow notch, teal jacket |

The [pinned Qwen-Image pipeline](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) runs directly on a Colab VM. The target is 768 × 960 pixels, 30 steps, true classifier-free guidance 4.0 and seeds 3301, 3302 and 3303 in each of eight panels. Reuse the same composition, subject description, background and negative prompt across styles. Keep all seeds without rerolling. The shared palette for briefs 01 and 04 makes jacket color alone insufficient.

This is a reduced-resolution feasibility test. The [M3.2 assessment](../m3_2_generators/README.md) covers direct inference with the original checkpoint. No third-party model, quantized substitute, LoRA or identity reference is added. Model terms, cloud processing permission and output review are distinct from approval to train on a particular set of images.

## Evaluation protocol

- Verify all 14 component hashes against the pinned public LFS manifest. Check the output names, plan fingerprint, file hashes, dimensions and pixel uniqueness before scoring. Reject flat images and mixed runtimes.
- Review every image for the four named cues, requested style, single visible subject, uncropped head, obvious artifacts and legible unwanted lettering. Note uncertainty and flag apparent age drift separately. A visual screen cannot certify absence of likeness or original authorship.
- Encode images with [SigLIP 2 Base/16 512](../../src/kao2koe/siglip.py) on CPU. Evaluate whole portraits padded to a square and fixed central crops independently. The crop spans the middle half of the width and starts 20% below the top. Neither view is a biometric test.
- For each image, rank the four opposite-style brief centroids by cosine similarity. Normalize the individual vectors and each mean. Require an outright win. Repeat with the matching seed removed from every candidate, leaving two images per centroid. Uniform guessing gives 25%. Report same-brief and different-brief mean cosine over every cross-style image pair.
- Rank the observed mean matched similarity against all 24 assignments of the four realistic groups to the four anime groups. Keep trios intact. There are only four independent briefs. Hair, age, glasses and clothing can all drive retrieval. This test cannot measure voice compatibility, exact identity retention or generalization to an unseen cast.

## Reproduction

Use separate environments for the CLI, Colab inference and local SigLIP evaluation. The two models use different Transformers versions. From the project root with an authenticated Google Colab CLI (tested with 0.8.1), use a fresh output directory. GPU time consumes compute units.

```sh
mkdir -p runs/m3.3
python experiments/m3_3_portraits/bundle.py > runs/m3.3/launch.py
colab new -s kao33 --gpu L4
colab exec -s kao33 --timeout 10800 -f runs/m3.3/launch.py
```

Check `colab sessions` before retrying a failed allocation. A server assignment can outlive a CLI timeout. The cell writes a few files in the fresh VM's working directory. [Setup](prepare.py) fetches the base release from Hugging Face there. Allow over 60 GiB of free disk. The runner encodes the prompts first, releases the text encoder and splits the image transformer across GPU and host memory when needed. It generates three seeds per call. A finished panel gets an atomic ZIP with three PNGs, hashes, timing and runtime metadata. An interrupted run can resume on the same VM if the inputs and execution settings are unchanged. Never mix panels from different experiments.

During this pilot, the CLI stopped waiting after 1,800 seconds of silence from the child process. The VM kept working. We checked progress via the CLI and copied completed panels using its contents client. The published wrapper now forwards output and emits progress every minute. If a client disconnects, check `colab ls -s kao33 content/pilot33` and confirm whether rendering is still active before starting another job.

Install `python -m pip install -e '.[vision]'` in the local evaluation environment. To copy the results and release the GPU, use the CLI and local Python respectively. A download failure or validation error should be investigated before deleting the only copy. Stop the session promptly after verification or if abandoning the run.

```sh
for brief in 01 02 03 04; do
  for style in anime realistic; do
    file="$brief-$style.zip"
    colab download -s kao33 "content/pilot33/$file" "runs/m3.3/$file" || exit 1
  done
done
python -c "from pathlib import Path; from experiments.m3_3_portraits.evaluate import unpack; print(len(unpack(Path('runs/m3.3'))[1]))" && colab stop -s kao33
colab sessions
```

If needed, fetch the [M2.3 vision weights](../m2_3_siglip/README.md) once with `python -m kao2koe.siglip --out models/siglip2-base-512`. Then run locally.

```sh
python -m experiments.m3_3_portraits.evaluate runs/m3.3 > runs/m3.3/measured.json
python -m experiments.m3_3_portraits.gallery runs/m3.3 runs/m3.3/gallery.html
python -m unittest discover -s tests -p 'test_portrait_pilot.py'
```

The gallery embeds the original images. An optional third argument points to a private review JSON file with a `records` array in plan order. Each record has `file`, `cues` (cue names mapped to Y, P or N), `corner_mark` (boolean) and `comment` fields. Keep it, the panel archives and the provenance records private. Retain only aggregate results in Git. Even with fixed seeds, GPU kernels and package versions can affect individual pixels.
