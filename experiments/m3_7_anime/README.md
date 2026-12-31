# M3.7 · TV anime prompts on Qwen-Image-2512

[Run metadata](results.json) · [Original plan](https://github.com/ThanatWongsamut/Kao2Koe/commit/3fe6bc2) · [Paired viewer builder](compare.py) · [Tests](../../tests/test_anime_prompts.py)

## Recommendation

**Use the revised prompt for the next TV anime portrait batch.** Across the 63 side-by-side comparisons, the most consistent change was in how the model drew faces and hair. It replaced much of the fine hatching and sculpted shading seen in M3.6 with clean contours, larger regions of flat color and simpler highlights. The effect was visible across all ten characters, including the older adults. Leave the realistic prompts unchanged.

The revised prompt also changed some haircuts, apparent ages and expressions. Check those against the brief before using a portrait for casting. Matching seeds helps compare prompts, but it does not guarantee the same face.

## What to look for in the private viewer

| Brief | Visual comparison |
|---|---|
| 03 · Silver bun | Fewer individual hair strands and fewer creases in shadow. The red glasses and pearls remain distinct. Fine lines around the eyes and forehead still convey age. The bun sits close to the upper edge in the rewrite. |
| 04 · White beard | Large white locks replace finely inked strands. The eyebrow gap remains elusive. Some variants place a short vertical mark on the forehead or scalp. |
| 08 · Blue glasses | The targeted clean-chin wording produced a bare-looking chin at 3301 and 3303. A white goatee remains at 3302. The standard brief still produced chin hair. |
| 12 · Oval lenses | The face has simpler cheek shadows and less pronounced creasing. The lens edges are still conspicuous. One standard portrait swaps the standing collar for a folded collar. |
| 13 · Lilac hair | The nose, jaw and neck have lighter outlines. Flat lilac shapes replace fine strands. The targeted haircut looks shorter, though some versions still resemble a bob. |
| 15 · Platinum buzz cut | The angular facial shading softens. The hair becomes longer and swept back, and 3302 adds forehead lines to a young adult. |
| 16 · Pompadour | The glasses and serious expression remain easy to read. The hair has broad highlights and the goatee is more clearly separated from the cheeks. |
| 17 · White streak | The revised streak prompt produces a distinct vertical white lock at 3302 and 3303. At 3301 it becomes a horizontal reflection. The original 2512 streak trio showed a vertical lock in all three. |
| 23 · Ginger beard | Freckles remain visible as the beard and curls simplify. The narrower eyes and softer smile change the expression. This pattern persists in the corner-omission variant. |
| 24 · Horseshoe moustache | The green frames and ginger hair stand out clearly. In the rewrite, the moustache still extends below the jaw like two straight cords. |

For a quick comparison, start with the standard **13** and **23** prompts, then switch to the **17** streak variant and view all seeds. The last example shows why a broad hair highlight can conflict with a specific hair marking. A useful follow-up would make the highlight wording conditional for streaks and very short hair, and leave age lines to each character's own description. These alternatives have not been tested.

## Execution and limits

- One AI reviewer (Codex) visually inspected all 21 sets of three pairs with the prompt versions visible. The observations are qualitative. No style score, human preference study or cross-style identity test was performed.
- Generation took 2,858.41 seconds (47 minutes 38 seconds), excluding setup and transfer. Both runs used an NVIDIA A100-SXM4-40GB with eight transformer blocks offloaded. All recorded runtime fields and the weight manifest matched M3.6.
- Colab allocated the GPU through the web interface after the CLI returned HTTP 503. The CLI ran inference. A transfer retry recovered the final four batches, and the runtime was released. All 63 new PNGs passed the plan, digest, format, uniqueness and runtime checks. The evaluator also validated the full M3.6 archive.
- These are repeated observations on a selected set of fictional briefs. The prompts changed together and were tested only on Qwen-Image-2512. The comparison cannot establish a preference for all anime work. No voice pairing or training took place.

## Question and design

Can we get the lighter lines and flat shadows of a TV anime frame from the same 2512 checkpoint? Inspect the images side by side. Look at outlines, shadows, hair and facial detail, then check whether the rendering still conveys the character's age, expression and distinctive features. Keep the comparison qualitative.

Use **every anime case** from [M3.6](../m3_6_checkpoint/README.md). Its anime subset contains ten fictional adult briefs, with 10 standard prompts, three variants omitting both corner instructions and eight attribute rewrites. Each of the 21 prompts has seeds 3301, 3302 and 3303. This gives 63 pairs with no seed selection. Reuse the archived 2512 output for each case. No realistic images enter the experiment.

### Prompt changes

Replace the style prefix in each positive prompt with this exact text.

> A single frame from a modern Japanese 2D TV anime. Thin, clean contour lines. Flat colors with one crisp cel-shadow tone. Expressive anime eyes, a simple nose and mouth, and a few fine lines to show age. Draw the hair in grouped locks with broad, simple highlights.

Append these terms to each case's own negative prompt.

> heavy black outlines, cross-hatching, dense pen strokes, etched skin texture, sculpted facial shadows, individually rendered hair strands, glossy 3D rendering

Every other word stays unchanged, including the existing attribute edits and corner omissions. This tests the two changes together. It cannot isolate their individual effects. Use the [same release and weights](../m3_6_checkpoint/README.md#release-and-license-check), BF16, 768 × 960, 30 steps and true CFG 4. The [design](design.py) and [tests](../../tests/test_anime_prompts.py) fix the full plan digest to `bf2729e5b5f9adec3a9f01d4581ea20449e196417dae7dea37a5c4738f300c6b`.

## Reproduce the comparison

Start with the verified local M3.6 archives in `runs/m3.6`. The evaluator validates the entire previous run before selecting the anime files. Keep these portraits on the local machine. Only the self-contained generation code, synthetic briefs, prompts and weight digests go to the Colab runtime.

Use the project's portrait dependencies and authenticated Colab CLI. Check the assignment before downloading weights. An allocated GPU uses compute units even during setup.

```sh
mkdir -p runs/m3.7
python -m experiments.m3_7_anime.bundle setup > runs/m3.7/setup.py
python -m experiments.m3_7_anime.bundle render > runs/m3.7/render.py
colab new -s kao37 --gpu A100
colab sessions
colab exec -s kao37 --timeout 14400 -f runs/m3.7/setup.py
colab exec -s kao37 --timeout 43200 -f runs/m3.7/render.py
```

Transfer completed batches as they finish. Repeat the loop if the next batch is still running. If logs disconnect, check remote files before retrying. A replacement runtime needs the same configuration and setup. Use `render --start-panel` with the first missing panel name to resume.

```sh
python -c 'from experiments.m3_7_anime.bundle import PANELS; print(*PANELS, sep="\n")' |
while read -r panel; do
  dest="runs/m3.7/$panel.zip"
  if [ ! -f "$dest" ]; then
    colab download -s kao37 "content/pilot37/$panel.zip" "$dest.part" || exit 1
    mv "$dest.part" "$dest" || exit 1
  fi
done
python -c "from pathlib import Path; from experiments.m3_7_anime import design; from experiments.m3_3_portraits.evaluate import unpack; print(len(unpack(Path('runs/m3.7'), design)[1]))" && colab stop -s kao37
colab sessions
python -m experiments.m3_7_anime.compare runs/m3.6 runs/m3.7 --sheets runs/m3.7/sheets --export runs/m3.7/compare > runs/m3.7/measured.json
python -m unittest discover -s tests
```

The [comparison tool](compare.py) produces one sheet per prompt with the baseline above the revision, an offline HTML viewer with full-size JPEG previews and a ZIP containing the 126 original PNG files, panel manifests and paired prompts. Choose a new export path for each run. Keep these exports private. The JSON report contains only run metadata and case counts.
