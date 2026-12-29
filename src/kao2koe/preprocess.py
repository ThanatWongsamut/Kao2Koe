"""Prepare portrait and character-sheet views locally for Kao2Koe M2.2."""

import argparse
from datetime import date, datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps, __version__ as PILLOW_VERSION

INPUT = "kao2koe.m2.2.input.v1"
OUTPUT = "kao2koe.m2.2.views.v1"
PANELS = ("neutral_face", "three_quarter", "upper_body",
          "expression_1", "expression_2", "expression_3")
ROLES = ("original", *PANELS)
SIZE = 512
BACKGROUND = (127, 127, 127)
MAX_BYTES = 64 * 1024 * 1024
MAX_PIXELS = 32_000_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate JSON key {key}")
        obj[key] = value
    return obj


def pair(values, name):
    require(isinstance(values, list) and len(values) == 2
            and all(type(v) is int and v >= 0 for v in values), f"invalid {name}")
    return values


def grid_boxes(grid, size):
    """Distribute remainder pixels across cells without losing the far edge."""
    require(set(grid) <= {"columns", "roles", "margin", "gutter"}, "unexpected grid parameter")
    cols, roles = grid["columns"], grid["roles"]
    require(type(cols) is int and isinstance(roles, list) and 1 <= cols <= len(roles) <= 64
            and len(roles) % cols == 0, "grid needs complete rows of roles")
    mx, my = pair(grid.get("margin", [0, 0]), "margin")
    gx, gy = pair(grid.get("gutter", [0, 0]), "gutter")
    rows = len(roles) // cols
    w = size[0] - 2 * mx - (cols - 1) * gx
    h = size[1] - 2 * my - (rows - 1) * gy
    require(w >= cols and h >= rows, "grid does not fit")
    boxes = {}
    for index, role in enumerate(roles):
        if role is None:
            continue
        require(role in PANELS and role not in boxes, "invalid or repeated grid role")
        row, col = divmod(index, cols)
        x, y = mx + col * gx, my + row * gy
        boxes[role] = [x + col * w // cols, y + row * h // rows,
                       x + (col + 1) * w // cols, y + (row + 1) * h // rows]
    return boxes


def regions(kind, asset, size):
    """Coordinates use oriented pixels, with exclusive right and bottom edges."""
    w, h = size
    if kind == "portrait":
        require("boxes" not in asset and "grid" not in asset, "portrait expects at most one box")
        boxes = {"original": asset.get("box", [0, 0, w, h])}
    else:
        require("box" not in asset and ("grid" in asset) != ("boxes" in asset),
                "sheet needs either grid or boxes")
        boxes = grid_boxes(asset["grid"], size) if "grid" in asset else asset["boxes"]
        require(isinstance(boxes, dict) and boxes and set(boxes) <= set(PANELS),
                "sheet needs at least one known panel role")
    previous = []
    for role, box in boxes.items():
        require(isinstance(box, list) and len(box) == 4 and all(type(v) is int for v in box),
                f"invalid box for {role}")
        x, y, r, b = box
        require(0 <= x < r <= w and 0 <= y < b <= h, f"out of bounds box for {role}")
        for left, top, right, bottom in previous:
            require(r <= left or b <= top or x >= right or y >= bottom,
                    f"overlapping panels at {role}")
        previous.append(box)
    return boxes


def prepare_view(image, box):
    """Flatten transparency before resampling. Rebuild the canvas without metadata."""
    crop = image.crop(box).convert("RGBA")
    opaque = Image.new("RGB", crop.size, BACKGROUND)
    opaque.paste(crop, mask=crop.getchannel("A"))
    require(any(lo != hi for lo, hi in opaque.getextrema()), "blank view, omit that role")
    require(max(crop.size) <= SIZE * min(crop.size), "extreme aspect ratio")
    scaled = ImageOps.contain(opaque, (SIZE, SIZE), Image.Resampling.LANCZOS)
    x, y = (SIZE - scaled.width) // 2, (SIZE - scaled.height) // 2
    result = Image.new("RGB", (SIZE, SIZE), BACKGROUND)
    result.paste(scaled, (x, y))
    return result, [x, y, x + scaled.width, y + scaled.height]


def identifier(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value),
            "invalid opaque ID")
    return value


def check_source(asset, split, today):
    """Check declarations before any image I/O. Evidence stays in the private register."""
    require(set(asset) <= {"asset_id", "path", "sha256", "rights", "box", "boxes", "grid"},
            "unexpected source field")
    identifier(asset["asset_id"])
    rights = asset["rights"]
    identifier(rights["id"])
    require(rights["h3_derived"] is False, "H3 or unknown lineage excluded")
    if split == "fixture":
        require(rights["origin"] == "project_fixture" and rights["preprocessing"] == "test_only",
                "fixture needs a project test source")
    else:
        require(rights["id"].casefold() != "pending", "pending rights record")
        require(rights["origin"] in ("commission", "licensed", "creator_original",
                                     "consented_photo", "reviewed_synthetic")
                and rights["preprocessing"] == "approved", "preprocessing not approved")
        require(date.fromisoformat(rights["valid_through"]) >= today, "expired preprocessing review")
    require(re.fullmatch("[0-9a-f]{64}", asset["sha256"]), "invalid source digest")


def read_source(root, asset):
    rel = Path(asset["path"])
    require(rel.parts and not rel.is_absolute() and ".." not in rel.parts, "unsafe input path")
    path = root / rel
    require(not path.is_symlink() and path.resolve().is_relative_to(root) and path.is_file(),
            "expected a local source file")
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    require(len(data) <= MAX_BYTES, "file too large")
    require(sha256(data).hexdigest() == asset["sha256"], "source checksum mismatch")
    with Image.open(BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as raw:
        require(raw.width * raw.height <= MAX_PIXELS and getattr(raw, "n_frames", 1) == 1,
                "expected a single image up to 32 megapixels")
        return ImageOps.exif_transpose(raw)


def process_character(row, root, stage, seen_pixels):
    cid = row["character_id"]
    folder = stage / cid
    folder.mkdir()
    views, sources = {}, {}
    for kind in ("portrait", "sheet"):
        if kind not in row:
            continue
        asset = row[kind]
        aid = asset["asset_id"]
        with read_source(root, asset) as image:
            sources[kind] = {"asset_id": aid, "sha256": asset["sha256"],
                             "rights_id": asset["rights"]["id"], "oriented_size": image.size}
            for role, box in regions(kind, asset, image.size).items():
                view, content = prepare_view(image, box)
                digest = sha256(view.tobytes()).digest()
                require(digest not in seen_pixels, f"repeated view at {cid}/{role}")
                seen_pixels.add(digest)
                path = folder / f"{role}.png"
                view.save(path)
                views[role] = {"asset_id": aid, "source_box": box, "content_box": content,
                               "path": path.relative_to(stage).as_posix(),
                               "sha256": sha256(path.read_bytes()).hexdigest()}
    available = [role for role in ROLES if role in views]
    # Keep all source views. Apply the six-view budget separately per input condition.
    selections = {"portrait": [r for r in available if r == "original"],
                  "sheet": [r for r in available if r in PANELS],
                  "combined": available[:6] if len(sources) == 2 else []}
    return {"character_id": cid, "family_id": row["family_id"], "split": row["split"],
            "sources": sources, "views": views, "view_mask": [r in views for r in ROLES],
            "selections": selections, "combined_overflow": available[6:]}


def run(manifest, out):
    """Check the entire batch and publish only after all requested views succeed."""
    require(not out.exists() and not out.is_symlink(), "choose a new output directory")
    manifest = manifest.resolve(strict=True)
    data = manifest.read_bytes()
    spec = json.loads(data, object_pairs_hook=unique_keys)
    require(spec.get("schema") == INPUT, "expected M2.2 input with scoped preprocessing rights")
    rows = spec["characters"]
    require(isinstance(rows, list) and rows, "empty character list")
    today = datetime.now(timezone.utc).date()
    ids, assets, digests = set(), set(), set()
    split = rows[0]["split"]
    require(split in ("development", "fixture"), "invalid split")
    for row in rows:
        cid = identifier(row["character_id"])
        identifier(row["family_id"])
        require(cid.casefold() not in ids, "duplicate character")
        ids.add(cid.casefold())
        require(row["split"] == split, "mixed splits")
        require("portrait" in row or "sheet" in row, f"no inputs for {cid}")
        for kind in ("portrait", "sheet"):
            if kind in row:
                asset = row[kind]
                check_source(asset, split, today)
                aid = asset["asset_id"].casefold()
                require(aid not in assets and asset["sha256"] not in digests, "reused source")
                assets.add(aid)
                digests.add(asset["sha256"])

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "views"
        stage.mkdir(mode=0o700)
        seen = set()
        records = []
        for row in rows:
            try:
                records.append(process_character(row, manifest.parent, stage, seen))
            except (OSError, ValueError) as exc:
                raise ValueError(f"{row['character_id']}: {exc}") from exc
        result = {"schema": OUTPUT, "input_sha256": sha256(data).hexdigest(),
                  "pillow": PILLOW_VERSION, "size": SIZE, "background_rgb": BACKGROUND,
                  "roles": ROLES, "scope": "preprocessing_only", "characters": records}
        (stage / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        stage.rename(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = run(args.manifest, args.out)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))
    rows = result["characters"]
    print(f"{len(rows)} characters, {sum(len(r['views']) for r in rows)} views in {args.out}")


if __name__ == "__main__":
    main()
