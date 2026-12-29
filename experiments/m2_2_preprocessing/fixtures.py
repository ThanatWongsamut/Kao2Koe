"""Write local geometric test patterns. No character artwork or external inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageDraw

from kao2koe.preprocess import INPUT, PANELS

COLORS = ("#118577", "#ec7047", "#4575b4", "#965aa4", "#c98b27", "#426788")


def pattern(size, number):
    """An asymmetric calibration target with a unique binary marker."""
    w, h = size
    image = Image.new("RGBA", size)
    pen = ImageDraw.Draw(image)
    u = min(w, h) // 16
    ink = "#152a35"
    pen.rounded_rectangle((u, u, w-u, h-u), radius=2*u, fill=COLORS[number % 6])
    pen.rectangle((2*u, 2*u, w-2*u, 3*u), fill=ink)
    pen.ellipse((2*u, 4*u, 7*u, 9*u), fill="white")
    pen.polygon([(w-7*u, 9*u), (w-2*u, 9*u), (w-2*u, 4*u)], fill=ink)
    for i in range(5):
        x = 2*u + i*2*u
        pen.rectangle((x, h-4*u, x+u, h-2*u), fill="white" if number >> i & 1 else ink)
    return image


def source(root, name, image, **layout):
    path = root / f"{name}.png"
    image.save(path)
    return {"asset_id": name, "path": path.name, "sha256": sha256(path.read_bytes()).hexdigest(),
            "rights": {"id": "geometry", "origin": "project_fixture", "h3_derived": False,
                       "preprocessing": "test_only"}, **layout}


def make(root):
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    for name in ("portrait", "grid", "partial", "both"):
        row = {"character_id": name, "family_id": f"family_{name}", "split": "fixture"}
        if name in ("portrait", "both"):
            row["portrait"] = source(root, f"{name}_p", pattern((320, 480), len(rows)))
        if name in ("grid", "both"):
            sheet = Image.new("RGBA", (960, 600), "#ff00ff")
            for i, role in enumerate(PANELS):
                tile = pattern((300, 276), 4 + i + 6 * (name == "both"))
                sheet.paste(tile, (18 + i % 3 * 312, 16 + i // 3 * 292))
            grid = {"columns": 3, "roles": PANELS, "margin": [18, 16], "gutter": [12, 16]}
            row["sheet"] = source(root, f"{name}_s", sheet, grid=grid)
        if name == "partial":
            sheet = Image.new("RGBA", (900, 500), "#ff00ff")
            boxes = {"neutral_face": [25, 30, 365, 455], "expression_2": [421, 70, 875, 345]}
            for i, (x, y, r, b) in enumerate(boxes.values()):
                sheet.paste(pattern((r-x, b-y), 16+i), (x, y))
            row["sheet"] = source(root, "partial_s", sheet, boxes=boxes)
        rows.append(row)
    manifest = root / "input.json"
    manifest.write_text(json.dumps({"schema": INPUT, "characters": rows}, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(make(parser.parse_args().folder))
