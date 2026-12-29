# M2.3 · SigLIP 2 feature extraction

[Extractor](../../src/kao2koe/features.py) · [Vision weights](../../src/kao2koe/siglip.py) · [Measured results](results.json) · [Checks](check.py)

The frozen image encoder turns each selected [M2.2 view](../m2_2_preprocessing/README.md) into one **768-dimensional** vector. A single portrait works on its own. Each panel of a character sheet gets its own vector. The encoder sees only RGB pixels. Role labels, identities and selections remain separate.

## What ran

We ran the real checkpoint on four project test cases containing 16 geometric images. All values were finite. The [M2.1 portraits](../m2_1_characters/README.md) still require permission for feature extraction and were excluded.

| Selection | Eligible examples | Vectors | Largest absolute change in a unit-vector component¹ |
|---|---:|---:|---:|
| Portrait | 2 | 2 | 5.96 × 10⁻⁷ |
| Sheet | 3 | 14 | 1.19 × 10⁻⁶ |
| Combined | 1 | 6 | 1.10 × 10⁻⁶ |
| Union of all selections | 4 | 16 | 1.19 × 10⁻⁶ |

¹ We compared one image per call against the corresponding rows of the batched union, two images per call. Identical batch settings produced byte-identical arrays and manifests in two local CPU runs. The largest absolute deviation from unit length was 5.33 × 10⁻⁸. The first two pooled outputs matched the standard Transformers loader and processor exactly. We tested Python 3.12, Torch 2.14.0, Transformers 5.16.1 and Pillow 12.3.0. Results can vary across hardware and software versions.

**Panel order check.** The two complete grids use matching colors and geometry with different small markers. For each of the six panels in the first grid we ranked the second grid's panels by cosine similarity. The corresponding panel ranked first in 6/6 cases. These are deliberately easy matches. This checks the pipeline and gives no estimate of character recognition, expression sensitivity or voice fit.

## Reproduce the run

From the repository root in a fresh Python 3.12 environment, prepare the local test inputs and fetch the checkpoint once. Use empty output paths. Skip the first two Python commands if those M2.2 folders already exist.

```sh
python -m pip install -e '.[vision]'
python experiments/m2_2_preprocessing/fixtures.py runs/m2.2/example
python -m kao2koe.preprocess runs/m2.2/example/input.json --out runs/m2.2/views
python -m kao2koe.siglip --out models/siglip2-base-512
```

The downloader uses byte ranges from the [pinned Google checkpoint](https://huggingface.co/google/siglip2-base-patch16-512/tree/a89f5c5093f902bf39d3cd4d81d2c09867f0724b). It checks the original tensor index and packs the 208 vision tensors into a local safetensors file, adjusting names and offsets. It preserves the original FP32 values and verifies the resulting file and both configurations by SHA-256. This needs about 374 MB and a server that supports range requests. No text tower, credentials or image uploads are required.

The following shell function runs the extractor offline. The first call is sufficient to produce the feature cache. The remaining calls reproduce the comparison.

```sh
export OMP_NUM_THREADS=4
extract_kao2koe_views() {
  python -m kao2koe.features --inputs runs/m2.2/example/input.json \
    --views runs/m2.2/views --model models/siglip2-base-512 \
    --condition "$1" --batch-size "$2" --out "runs/m2.3/$3"
}
extract_kao2koe_views all 2 all
extract_kao2koe_views all 2 replay
for mode in portrait sheet combined all
do
  extract_kao2koe_views "$mode" 1 "$mode-single"
done
python experiments/m2_3_siglip/check.py runs/m2.3
python -m unittest discover -s tests
```

The comparison script checks the project test cases only. The unit tests use a stand-in encoder and need no checkpoint. The extractor defaults to CPU and also accepts `--device cuda` or `--device mps`. Only CPU was validated here.

## Using independently cleared character images

Use the exact M2.2 input JSON as `--inputs` and the corresponding output directory as `--views`. For a development batch, supply a current private `--rights data/feature-rights.json` after checking the [data policy](../../docs/data-policy.md). Preprocessing approval alone is insufficient.

The separate review file binds the exact output manifest and the selected original assets. The example below is deliberately on hold. Use the actual asset ID as the key. For each verified, eligible source record its rights ID, original SHA-256, explicit H3 exclusion, `feature_extraction` decision (`approved` for an active grant) and last valid UTC date. A change to the view manifest requires a fresh review.

```json
{
  "views_sha256": "<SHA-256 of the M2.2 output manifest.json>",
  "assets": {
    "art_01": {
      "rights_id": "review_01",
      "source_sha256": "<SHA-256 of the original source file>",
      "feature_extraction": "hold",
      "valid_through": "YYYY-MM-DD",
      "h3_derived": null
    }
  }
}
```

The program checks the declared grant, lineage, expiry and image digests. Only selected sources require feature approval. A held sheet can be excluded with `--condition portrait`. A failed check stops the entire requested run. Verify consent, revocations and the source chain privately before each run. Keep the fixture split exclusive to project test patterns. Never label research data as fixtures or use H3-derived content.

## Reading the cache

- `pooled.npy` contains the learned attention pooling output of the frozen vision tower, in float32. `unit.npy` is the same matrix normalized per row for cosine comparisons. Neither array contains a character-level average. View fusion remains separate.
- `manifest.json` maps each zero-based matrix row to an image digest, source asset, character and view role. It also records model, input, review and array digests. The original M2.2 manifest links back to source and rights IDs.
- Use `characters[].selections` to look up ordered row indices. The default `all` shares rows across conditions. A combined input uses at most six roles. The final expression remains available to the sheet-only condition. Compare `available_mask` with `encoded_mask` to see missing and omitted views. No dummy vector stands in for an absent image. `skipped` lists cases without the requested input.
- Keep caches under ignored local storage. Permission for feature extraction does not imply permission for training, evaluation, sharing or downstream use. Invalidate derived features on withdrawal or expiry.

```python
import json
from pathlib import Path
import numpy as np

root = Path("runs/m2.3/all")
meta = json.loads((root / "manifest.json").read_text())
vectors = np.load(root / "pooled.npy", allow_pickle=False)
for case in meta["characters"]:
    for mode, indices in case["selections"].items():
        roles = [meta["rows"][i]["role"] for i in indices]
        print(case["character_id"], mode, roles, vectors[indices].shape)
```
