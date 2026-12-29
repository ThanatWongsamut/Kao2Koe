"""Make four geometric robot icons for a controlled input sensitivity check."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageDraw

from kao2koe.preprocess import INPUT


def robot(index, color):
    bg, ink, glow = "#f6f1e5", "#162936", "#fff5ce"
    image = Image.new("RGB", (512, 512), bg)
    pen = ImageDraw.Draw(image)
    pen.rounded_rectangle((66, 396, 446, 650), 100, color, ink, 10)
    pen.rounded_rectangle((196, 320, 316, 427), 18, ink)
    pen.line((256, 132, 256, 56), ink, 12)
    pen.ellipse((231, 28, 281, 78), color, ink, 9)
    pen.rounded_rectangle((29, 195, 483, 292), 20, color, ink, 9)
    radius = [35, 124, 85, 15][index]
    pen.rounded_rectangle((68, 104, 444, 391), radius, color, ink, 10)
    pen.rounded_rectangle((102, 153, 410, 342), min(radius, 80), ink)
    for x in (190, 322):
        if index == 0:
            pen.arc((x-37, 195, x+37, 269), 190, 350, glow, 13)
        elif index == 1:
            pen.ellipse((x-22, 190, x+22, 246), glow)
            pen.ellipse((x-42, 247, x+6, 263), color)
        elif index == 2:
            pen.ellipse((x-43, 179, x+43, 265), glow)
            pen.ellipse((x-4, 205, x+24, 247), ink)
        else:
            d = 1 if x < 256 else -1
            pen.line((x-39, 220-17*d, x+39, 220+17*d), glow, 16)
    if index < 2:
        r = [59, 31][index]
        pen.arc((256-r, 247-r, 256+r, 247+r), 12, 168, glow, 10)
    elif index == 2:
        pen.ellipse((239, 273, 273, 307), glow)
    else:
        pen.line((214, 284, 298, 284), glow, 12)
    pen.ellipse((235, 451, 277, 493), glow, ink, 7)
    return image


def make(folder):
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, color in enumerate(("#f66338", "#e1acd5", "#84c8ab", "#516581")):
        cid = f"R{i+1}"
        path = folder / f"{cid}.png"
        robot(i, color).save(path)
        asset = dict(asset_id=cid, path=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                     rights=dict(id="robot_geometry", origin="project_fixture",
                                 h3_derived=False, preprocessing="test_only"))
        rows.append(dict(character_id=cid, family_id="robots", split="fixture", portrait=asset))
    (folder / "input.json").write_text(json.dumps(dict(schema=INPUT, characters=rows), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    make(parser.parse_args().folder)
