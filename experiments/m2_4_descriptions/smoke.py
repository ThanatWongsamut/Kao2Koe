"""Run one project test direction through VoxCPM2 in three languages."""

import argparse
import json
from pathlib import Path

from kao2koe.descriptions import BANK, LANGUAGES, SCHEMA, VOX, prompts
from kao2koe.features import document
from kao2koe.pilot import render_file
from kao2koe.preprocess import require
from kao2koe.voxcpm2 import Renderer


def smoke(report, out, offline):
    result, digest = document(report)
    bank, bank_sha = document(BANK)
    require(result["schema"] == SCHEMA and result["split"] == "fixture"
            and result["bank_sha256"] == bank_sha and result["voxcpm2"] == VOX,
            "expected M2.4 project test output")
    case, = [c for c in result["cases"] if c["character_id"] == "both"
             and c["condition"] == "combined"]
    first = case["choices"][0]
    direction, = [d for d in bank["directions"] if d["id"] == first["id"]]
    expected = prompts(direction["voice"], bank["lines"])
    require(first["prompts"] == expected, "changed design prompts")
    out.mkdir(parents=True, exist_ok=False)
    renderer = Renderer(VOX, "cpu", offline)
    clips = {}
    for lang in LANGUAGES:
        clips[lang] = render_file(renderer, expected[lang], 42, out / f"{lang}.wav")
        print(lang, clips[lang], flush=True)
    summary = dict(descriptions_sha256=digest, direction=first["id"], model=VOX,
                   synthetic=True, mode="independent_voice_design", clips=clips)
    (out / "clips.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    smoke(args.report, args.out, args.offline)
