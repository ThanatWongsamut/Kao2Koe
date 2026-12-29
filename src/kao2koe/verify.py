"""Verify a local M1.1 run without loading the model, and build a listening copy."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from .pilot import LANGUAGES, digest, measure, validate


def verify(folder: Path):
    design = json.loads((folder / "reference.json").read_text(encoding="utf-8"))
    render = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    validate(design["config"])
    if design["phase"] != "design" or render["phase"] != "render":
        raise ValueError("Missing design or render phase.")
    if design["config"] != render["config"]:
        raise ValueError("Experiment settings differ.")
    if render["reference_sha256"] != design["clips"]["reference"]["sha256"]:
        raise ValueError("Reference hash differs between phases.")
    if set(render["clips"]) != set(LANGUAGES) or set(design["clips"]) != {"reference"}:
        raise ValueError("Expected one reference and three renders.")
    clips = {}
    for name, row in {**design["clips"], **render["clips"]}.items():
        wav = folder / f"{name}.wav"
        if row["file"] != wav.name or row["sha256"] != digest(wav):
            raise ValueError(f"{name}: file changed since synthesis.")
        samples, rate = sf.read(wav)
        stats = measure(samples, rate)
        if sf.info(wav).subtype != "PCM_24" or stats["peak"] >= 1.0:
            raise ValueError(f"{name}: expected PCM_24 with headroom.")
        if row["sample_rate"] != rate or any(row[k] != v for k, v in stats.items()):
            raise ValueError(f"{name}: recorded measurements do not match the WAV.")
        clips[name] = samples
    return clips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/m1.1"))
    parser.add_argument("--preview", action="store_true", help="Concatenate th, en, ja with 0.5 s gaps.")
    args = parser.parse_args()
    clips = verify(args.out)
    for name, samples in clips.items():
        print(f"{name}: {len(samples) / 48000:.2f} seconds, verified")
    if args.preview:
        gap = np.zeros(24000)
        combined = np.concatenate([clips["th"], gap, clips["en"], gap, clips["ja"]])
        sf.write(args.out / "preview.wav", combined, 48000, subtype="PCM_24")


if __name__ == "__main__":
    main()
