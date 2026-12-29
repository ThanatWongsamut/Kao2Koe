# M2.2 · Portrait and 設定資料 preprocessing

[Offline box picker](mark.html) · [Python command](../../src/kao2koe/preprocess.py) · [Tests](../../tests/test_preprocess.py) · [Research plan](../../docs/research-plan.md)

Prepare a single portrait, a multi-panel sheet or both for one character. Each available view becomes a separate **512 × 512 RGB PNG**. The manifest identifies missing views so later stages can mask them. Processing runs offline, leaves the originals intact and requires no model downloads.

## Run a complete example

From the repository root, run these commands with Python 3.12 and new output folders.

```sh
python -m pip install -e '.[portraits]'
python experiments/m2_2_preprocessing/fixtures.py runs/m2.2/example
python -m kao2koe.preprocess runs/m2.2/example/input.json --out runs/m2.2/views
python -m unittest discover -s tests -p test_preprocess.py
```

The [example generator](fixtures.py) uses asymmetric geometric targets. Colored margins expose cropping mistakes and small markers distinguish panels. Inspect `runs/m2.2/views/manifest.json` next to the per-character folders.

| Example | Saved PNGs | Portrait only | Sheet only | Combined |
|---|---:|---:|---:|---:|
| Transparent 320 × 480 portrait | 1 | 1 | — | — |
| Six panels in a 3 × 2 grid | 6 | — | 6 | — |
| Two irregular panels | 2 | — | 2 | — |
| Portrait and six panels | 7 | 1 | 6 | 6 |

**Local result.** All 16 outputs matched byte for byte on a second run with Pillow 12.3.0. The tests check geometry, panel order, empty slots, margin exclusion, EXIF orientation, source integrity, metadata removal, permissions and failure handling. These examples test the software. They provide no evidence about face detection or casting quality. The [M2.1 collection](../m2_1_characters/README.md) remains pending. No private portraits entered this experiment.

## Mark a reference locally

Open the repository copy of `mark.html` in a modern browser. When using GitHub, download the file first. To practice, open `partial_s.png` from the example folder. Select a role, then drag across the corresponding artwork. Choose **Save draft JSON**. For a portrait you can keep the whole frame or draw a single box. The picker uses local browser APIs and makes no network requests.

The picker exports one draft per file, with a source checksum and **pending** rights fields. Keep each draft beside its image. A draft cannot run until the private review below is complete. For paired inputs copy the `sheet` object into the same character record as the `portrait`. Assign unique opaque character and asset IDs when batching. Use the same family ID for related variants.

### Private input contract

Keep material under an ignored directory such as `data/`. Use one JSON document with schema `kao2koe.m2.2.input.v1` and a `characters` array. See the generated `input.json` for complete examples. Each row has `character_id`, `family_id`, `split` and one or both of `portrait` and `sheet`. Each source has an `asset_id`, relative `path`, lowercase `sha256`, `rights` and any layout fields. IDs start with a letter or digit and use up to 64 ASCII letters, digits, underscores or hyphens.

- **Development.** Use `split: development`. First verify the [private rights record](../../docs/data-policy.md) covers local preprocessing of the exact asset and all upstream sources. Record its opaque `rights.id`, reviewed `origin` (commission, licensed, creator_original, consented_photo or reviewed_synthetic), `h3_derived: false`, `preprocessing: approved` and `valid_through` as the last valid UTC date in YYYY-MM-DD format. Recheck the register for withdrawals before every run. The program checks declarations and cannot authenticate evidence.
- **Tests.** The separate `fixture` split is for project test patterns only. Keep its `project_fixture` origin and `test_only` status out of research. A batch cannot mix splits. Never relabel pending images as fixtures.
- **Exclusions.** Unknown lineage, H3 derivatives, held or expired permissions and the M2.1 intake schema are rejected. Keep prompts, names, voice instructions and consent evidence out of the image inputs. Approval for preprocessing grants no downstream rights.

### Choose a layout

**Portrait.** Omit `box` to keep the entire frame. For a face crop, supply `"box": [left, top, right, bottom]`. Coordinates refer to the displayed image after EXIF rotation or reflection. The origin is top left. Right and bottom are exclusive.

**Regular sheet.** Add a `grid` to the sheet source. This example matches the 960 × 600 test pattern. Margins and gutters are horizontal and vertical pixel counts and default to zero. Specify each cell in reading order, using `null` for an unused cell. The list must contain complete rows. Up to 64 cells and six named roles are supported.

```json
{
  "grid": {
    "columns": 3,
    "margin": [18, 16],
    "gutter": [12, 16],
    "roles": ["neutral_face", "three_quarter", "upper_body",
              "expression_1", "expression_2", "expression_3"]
  }
}
```

**Irregular sheet.** Supply `boxes` instead of a grid. Use non-overlapping rectangles and omit missing roles. This is the two-panel example.

```json
{
  "boxes": {
    "neutral_face": [25, 30, 365, 455],
    "expression_2": [421, 70, 875, 345]
  }
}
```

Verify the crops visually. The program does not infer roles, recognize characters, find faces or remove text inside a selected box. Use approved views of one character per row. A uniform crop or exact duplicate output fails the batch. Mark unused cells explicitly. Keep the source data and outputs private.

## Output contract for M2.3

- Accept a static PNG, JPEG or WebP up to 64 MiB and 32 megapixels. Apply EXIF orientation, crop, composite transparency onto RGB (127, 127, 127), fit with Lanczos resampling and center on the same gray. This preserves the aspect ratio to pixel rounding. Use sRGB inputs. The command strips metadata and does no ICC conversion or model-specific normalization.
- `manifest.json` records the input digest, Pillow version, source and rights IDs, original hashes, oriented sizes, source and output content boxes, relative PNG paths and output digests. Batch validation precedes image loading. The completed directory appears only after every view succeeds. Existing outputs are never reused.
- The seven entries of `view_mask` follow `roles` in order, starting with `original` and then the six grid roles above. A false value has no image file. For the irregular example the mask is `[false, true, false, false, false, true, false]`.
- Read `selections` for the requested condition. An empty list means the condition is unavailable. The combined condition requires both sources. It keeps the original and the first five available sheet roles in canonical order. With all seven present, `expression_3` stays on disk and in the sheet-only selection, and appears in `combined_overflow`. This fixed rule implements the six-view budget and has yet to be evaluated for casting.
- Before extracting features, recheck permissions for that purpose. Only use the eligible, selected image files and role labels. No embeddings or auditions are produced in M2.2.
