"""Extract local SigLIP 2 pooled features from selected M2.2 views."""

import argparse
from datetime import datetime, timezone, date
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from . import preprocess as prep
from .preprocess import require, identifier, ROLES, PANELS
from .siglip import Encoder, WIDTH

SCHEMA = "kao2koe.m2.3.features.v1"
CONDITIONS = ("portrait", "sheet", "combined")


def document(path):
    data = path.read_bytes()
    return json.loads(data, object_pairs_hook=prep.unique_keys), sha256(data).hexdigest()


def check_grant(asset, grants, today):
    aid = asset["asset_id"]
    grant = grants.get(aid)
    require(grant and grant["rights_id"] == asset["rights"]["id"]
            and grant["source_sha256"] == asset["sha256"]
            and grant["feature_extraction"] == "approved"
            and grant["h3_derived"] is False
            and date.fromisoformat(grant["valid_through"]) >= today,
            f"missing or invalid feature approval for {aid}")


def check_row(row, spec, split):
    cid = identifier(row["character_id"])
    identifier(row["family_id"])
    require(all(row[k] == spec[k] for k in ("character_id", "family_id", "split"))
            and row["split"] == split, f"mismatched character or split at {cid}")
    sources = row["sources"]
    kinds = {kind for kind in ("portrait", "sheet") if kind in spec}
    require(kinds and set(sources) == kinds, f"source mismatch for {cid}")
    boxes = {}
    for kind in kinds:
        source, asset = sources[kind], spec[kind]
        require(source["asset_id"] == asset["asset_id"] and source["sha256"] == asset["sha256"]
                and source["rights_id"] == asset["rights"]["id"], f"wrong source for {cid}")
        boxes.update(prep.regions(kind, asset, source["oriented_size"]))
    views = row["views"]
    require(set(views) == set(boxes) and row["view_mask"] == [k in views for k in ROLES],
            f"wrong views or mask for {cid}")
    for role, view in views.items():
        source = sources["portrait" if role == "original" else "sheet"]
        require(view["asset_id"] == source["asset_id"] and view["source_box"] == boxes[role]
                and view["path"] == f"{cid}/{role}.png", f"wrong lineage or path for {cid}/{role}")
    panels = [r for r in PANELS if r in views]
    original = ["original"] if "original" in views else []
    both = original + panels if original and panels else []
    require(row["selections"] == dict(portrait=original, sheet=panels, combined=both[:6])
            and row["combined_overflow"] == both[6:], f"invalid selections for {cid}")


def plan(inputs, root, condition, rights):
    spec, input_sha = document(inputs)
    manifest, views_sha = document(root / "manifest.json")
    require(spec["schema"] == prep.INPUT and manifest["schema"] == prep.OUTPUT
            and manifest["scope"] == "preprocessing_only" and manifest["input_sha256"] == input_sha
            and manifest["roles"] == list(ROLES) and manifest["size"] == prep.SIZE,
            "expected linked M2.2 inputs and views")
    rows = manifest["characters"]
    require(rows and len(rows) == len(spec["characters"]), "incomplete M2.2 inventory")
    split = rows[0]["split"]
    require(split in ("fixture", "development"), "unsupported split")
    grants, rights_sha = {}, None
    if split == "development":
        require(rights is not None, "development requires separate feature approvals")
        review, rights_sha = document(rights)
        require(review["views_sha256"] == views_sha, "approval does not cover this manifest")
        grants = review["assets"]
    else:
        require(rights is None, "fixture runs must stay separate from research")
    today = datetime.now(timezone.utc).date()
    require(condition in (*CONDITIONS, "all"), "unknown condition")
    requested = CONDITIONS if condition == "all" else (condition,)
    entries, characters, skipped = [], [], []
    cids, assets, hashes = set(), set(), set()
    for row, raw in zip(rows, spec["characters"], strict=True):
        check_row(row, raw, split)
        cid = row["character_id"]
        require(cid.casefold() not in cids, "duplicate character")
        cids.add(cid.casefold())
        selected = {k: row["selections"][k] for k in requested if row["selections"][k]}
        wanted = {r for roles in selected.values() for r in roles}
        if not wanted:
            skipped.append(cid)
            continue
        for kind in row["sources"]:
            if not wanted.intersection(("original",) if kind == "portrait" else PANELS):
                continue
            asset = raw[kind]
            prep.check_source(asset, split, today)
            aid = asset["asset_id"].casefold()
            require(aid not in assets, "duplicate source ID")
            assets.add(aid)
            if split == "development":
                check_grant(asset, grants, today)
        indices = {}
        for role in ROLES:
            if role not in wanted:
                continue
            view = row["views"][role]
            require(view["sha256"] not in hashes, "reused view")
            hashes.add(view["sha256"])
            indices[role] = len(entries)
            entries.append(dict(character_id=cid, role=role, asset_id=view["asset_id"],
                                path=view["path"], sha256=view["sha256"]))
        characters.append(dict(character_id=cid, family_id=row["family_id"],
                               available_mask=row["view_mask"], encoded_mask=[r in wanted for r in ROLES],
                               selections={k: [indices[r] for r in roles] for k, roles in selected.items()}))
    require(entries, "no eligible views for this condition")
    return dict(schema=SCHEMA, split=split, condition=condition, input_sha256=input_sha,
                views_sha256=views_sha, review_sha256=rights_sha, roles=list(ROLES),
                characters=characters, skipped=skipped, rows=entries)


def read_image(root, entry):
    path = root / entry["path"]
    require(path.is_file() and not path.is_symlink() and not path.parent.is_symlink(),
            "expected a regular view file")
    with path.open("rb") as stream:
        data = stream.read(2 * 1024 * 1024)
        require(not stream.read(1) and sha256(data).hexdigest() == entry["sha256"],
                f"view checksum failed for {entry['path']}")
    with Image.open(BytesIO(data), formats=("PNG",)) as im:
        require(im.size == (prep.SIZE, prep.SIZE) and im.mode == "RGB" and im.n_frames == 1,
                "expected a 512 px square RGB PNG")
        return im.copy()


def run(inputs, views, model, out, *, condition="all", rights=None, batch_size=2, device="cpu"):
    require(batch_size > 0, "batch size must be positive")
    require(not out.exists() and not out.is_symlink(), "choose a new output folder")
    result = plan(inputs, views, condition, rights)
    encoder = Encoder(model, device)
    rows = result["rows"]
    pooled = np.empty((len(rows), WIDTH), dtype=np.float32)
    for start in range(0, len(rows), batch_size):
        images = [read_image(views, entry) for entry in rows[start:start + batch_size]]
        batch = encoder(images)
        require(batch.shape == (len(images), WIDTH) and np.isfinite(batch).all(), "invalid model output")
        pooled[start:start + len(images)] = batch
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    require(np.isfinite(norms).all() and (norms > 0).all(), "invalid vector norm")
    result.update(encoder=encoder.metadata, batch_size=batch_size, arrays={})
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "features"
        stage.mkdir(mode=0o700)
        for name, matrix in (("pooled", pooled), ("unit", pooled / norms)):
            path = stage / f"{name}.npy"
            np.save(path, matrix, allow_pickle=False)
            result["arrays"][name] = dict(path=path.name, shape=list(matrix.shape),
                                          sha256=sha256(path.read_bytes()).hexdigest())
        (stage / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        stage.rename(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "views", "model", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--rights", type=Path, help="private extraction grants for development")
    parser.add_argument("--condition", choices=(*CONDITIONS, "all"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    try:
        result = run(**vars(args))
    except (ValueError, TypeError, KeyError, AttributeError, OSError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))
    print(f"{len(result['characters'])} characters, {len(result['rows'])} views, {WIDTH} features per view")


if __name__ == "__main__":
    main()
