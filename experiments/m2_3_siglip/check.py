"""Compare real M2.3 CPU outputs on the four project test cases."""

import argparse
import json
from pathlib import Path

import numpy as np

from kao2koe.features import SCHEMA, document
from kao2koe.preprocess import PANELS, require
from kao2koe.siglip import REVISION, WIDTH


def load(folder, condition, count, batch):
    data, _ = document(folder / "manifest.json")
    require(data["schema"] == SCHEMA and data["split"] == "fixture"
            and data["encoder"]["revision"] == REVISION and data["condition"] == condition
            and data["batch_size"] == batch, "unexpected run")
    keys = [(row["character_id"], row["role"]) for row in data["rows"]]
    require(len(keys) == len(set(keys)) == count, "unexpected row count")
    pooled, unit = [np.load(folder / f"{name}.npy", allow_pickle=False) for name in ("pooled", "unit")]
    require(pooled.shape == unit.shape == (count, WIDTH) and pooled.dtype == unit.dtype == np.float32
            and np.isfinite(pooled).all() and np.isfinite(unit).all(), "invalid feature matrix")
    np.testing.assert_allclose(unit, pooled / np.linalg.norm(pooled, axis=1, keepdims=True), atol=1e-7)
    return keys, pooled, unit


def compare(root):
    keys, pooled, unit = load(root / "all", "all", 16, 2)
    repeated = all((root / "all" / f).read_bytes() == (root / "replay" / f).read_bytes()
                   for f in ("manifest.json", "pooled.npy", "unit.npy"))
    norms = np.linalg.norm(unit.astype(float), axis=1)
    errors = {}
    for condition, count in (("portrait", 2), ("sheet", 14), ("combined", 6), ("all", 16)):
        others, _, vectors = load(root / f"{condition}-single", condition, count, 1)
        expected = unit[[keys.index(k) for k in others]]
        errors[condition] = float(np.abs(vectors - expected).max())
        np.testing.assert_allclose(vectors, expected, rtol=0, atol=1e-5)
    # Two project grids use matching colors and layouts with different small markers.
    a, b = [unit[[keys.index((cid, role)) for role in PANELS]].astype(float)
            for cid in ("grid", "both")]
    scores = (a @ b.T) / np.outer(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
    return dict(revision=REVISION, pooled_shape=list(pooled.shape), finite=True,
                max_unit_norm_error=float(np.abs(norms - 1).max()), replay_byte_identical=repeated,
                max_abs_unit_delta_single_vs_batched=errors, panel_order=list(PANELS),
                grid_to_both_cosines=scores.round(6).tolist(),
                corresponding_panels_ranked_first=int((scores.argmax(1) == np.arange(6)).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(compare(parser.parse_args().root), indent=2))
