"""Offline inventory checks for the M2.1 synthetic portrait intake only."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import re

import numpy as np

DOMAINS = ("anime", "realistic")
LANGUAGES = ("th", "en", "ja")
USES = ("feature_extraction", "listening", "training", "evaluation", "external_processing",
        "public_release", "commercial_use")
SOURCE = "OpenAI image_gen"
SCHEMA = "kao2koe.m2.1.v1"


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_manifest(data):
    """Validate a closed, text-only generation cohort. Never grant permissions."""
    check(data["schema"] == SCHEMA, "unexpected schema")
    rights = data["rights"]
    check(rights["generator"] == SOURCE and rights["input_assets"] == []
          and rights["source_kind"] == "synthetic_text_only"
          and rights["h3_derived"] is False, "unexpected origin")
    check(rights["status"] == "pending" and rights["approved_at"] is None
          and rights["uses"] == dict.fromkeys(USES, "hold"), "expected intake hold")
    check(rights["terms"] and rights["generator_version"]
          and rights["review_before"] and rights["retention"], "missing provenance")
    rows = data["characters"]
    check(len(rows) == 24, "expected 24 characters")
    for key in ("character_id", "family_id", "sha256", "prompt", "source_id"):
        check(len({row[key] for row in rows}) == 24, f"duplicate {key}")
    for row in rows:
        cid = row["character_id"]
        check(re.fullmatch(r"K[0-9]{2}", cid), "invalid character ID")
        check(row["family_id"] == f"fam_{cid}" and row["split"] == "development"
              and row["rights_id"] == rights["id"] and row["view"] == "original"
              and row["source_id"].strip() and row["prompt"].strip(), f"{cid} lineage")
        check(re.fullmatch(r"[0-9a-f]{64}", row["sha256"]), f"{cid} checksum")
        check(row["path"] == f"images/{cid}.png", f"{cid} path")
    counts = Counter((row["domain"], row["audition_language"]) for row in rows)
    check(counts == dict.fromkeys(product(DOMAINS, LANGUAGES), 4), "unbalanced panel")
    return {d: {lang: counts[d, lang] for lang in LANGUAGES} for d in DOMAINS}


def inspect_image(path, row):
    from PIL import Image

    check(path.is_file() and not path.is_symlink(), f"invalid input {path.name}")
    with path.open("rb") as stream:
        check(sha256(stream.read()).hexdigest() == row["sha256"], f"{path.name} changed")
        stream.seek(0)
        with Image.open(stream, formats=["PNG"]) as image:
            w, h = image.size
            check(w == h and 512 <= w <= 4096 and [w, h] == row["size"]
                  and image.mode == "RGB" and image.n_frames == 1, f"{path.name} format")
            rgb = np.asarray(image)
            pixels = sha256(rgb.tobytes()).digest()
            # Compare adjacent block means. This screen is sensitive to layout,
            # so similar compositions need visual review, even for different people.
            gray = rgb.mean(axis=2)
            grid = np.array([[cell.mean() for cell in np.array_split(strip, 9, axis=1)]
                             for strip in np.array_split(gray, 8)])
            signature = np.diff(grid, axis=1) > 0
    return pixels, signature


def audit(root):
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    balance = check_manifest(data)
    rows = data["characters"]
    folder = root / "images"
    check(not folder.is_symlink() and {p.name for p in folder.iterdir()}
          == {Path(r["path"]).name for r in rows}, "unexpected image inventory")
    pixels, signatures = zip(*(inspect_image(root / r["path"], r) for r in rows))
    check(len(set(pixels)) == 24, "identical decoded images")
    distances = [int(np.count_nonzero(a != b)) for a, b in combinations(signatures, 2)]
    return {
        "schema": SCHEMA, "characters": len(rows), "original_views": len(rows),
        "audition_slots": balance, "square_edge_px": sorted({r["size"][0] for r in rows}),
        "distinct_pixel_arrays": len(set(pixels)), "pairs_checked": len(distances),
        "min_dhash_distance": min(distances),
        "pairs_at_most_5_bits_apart": sum(d <= 5 for d in distances),
        "pending_review": len(rows), "approved_for_training": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="private folder containing manifest.json and images/")
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.root), indent=2))
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
