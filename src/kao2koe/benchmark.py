"""M1.3: design synthetic references, screen them, then render and score a 3 x 3 grid."""
import argparse
import csv
import json
import platform
from importlib.metadata import version
from itertools import combinations, product
from pathlib import Path

import numpy as np

from .pilot import LANGUAGES, Renderer, digest, render_file
from .similarity import MODEL, REVISION, checked_audio, cosine_matrix, load_encoder, read_json

VOICES = tuple(f"{lang}{i}" for lang in LANGUAGES for i in range(1, 5))
REFERENCE = "reference"
DESIGN = Path("experiments/m1_3_benchmark/design.json")
FLAG = 0.90  # Exploratory redundancy screen, never a speaker verification threshold.


def validate(config):
    if set(config["stories"]) != set(LANGUAGES) or set(config["lines"]) != set(LANGUAGES):
        raise ValueError("Expected three source stories and three target lines")
    if set(config["voices"]) != set(VOICES):
        raise ValueError("Expected four voices per language")
    seeds, briefs = zip(*config["voices"].values())
    if len(set(briefs)) != len(VOICES) or len(set(seeds)) != len(VOICES):
        raise ValueError("Give each synthetic voice its own seed and description")
    if any(not s.strip() for s in (*briefs, *config["stories"].values(), *config["lines"].values())):
        raise ValueError("Empty voice description or script")
    all_seeds = [s + offset for s in seeds for offset in range(4)]
    if len(set(all_seeds)) != len(all_seeds) or min(all_seeds) < 0 or max(all_seeds) >= 2**32:
        raise ValueError("Invalid or overlapping seeds")


def job(config, voice, target):
    seed, description = config["voices"][voice]
    if target == REFERENCE:
        return f"({description})" + config["stories"][voice[:2]], seed
    return config["lines"][target], seed + 1 + LANGUAGES.index(target)


def check(path, text, seed, ref_hash):
    meta = read_json(path.with_suffix(".json"))
    if (meta["text"], meta["seed"], meta["reference_sha256"]) != (text, seed, ref_hash):
        raise ValueError(f"{path}: prompt, seed or reference changed")
    return checked_audio(path, meta), meta


def save_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def collect(root, config, references_only=False):
    clips, rows = {}, {}
    hashes = set()
    for voice in VOICES:
        ref_hash = None
        for label in (REFERENCE,) if references_only else (REFERENCE, *LANGUAGES):
            path = root / voice / f"{label}.wav"
            key = voice if label == REFERENCE else f"{voice}_{label}"
            audio, row = check(path, *job(config, voice, label), ref_hash)
            if row["sha256"] in hashes:
                raise ValueError(f"Repeated recording at {key}")
            hashes.add(row["sha256"])
            clips[key] = audio
            rows[key] = row
            if label == REFERENCE:
                ref_hash = row["sha256"]
    return clips, rows


def synthesize(root, config, design, offline, factory=Renderer):
    root.mkdir(exist_ok=True, parents=True)
    settings = root / "design.json"
    if settings.exists() and read_json(settings) != config:
        raise ValueError("Configuration changed. Use a new run folder.")
    if not settings.exists():
        save_json(settings, config)
    if not design:
        _, references = collect(root, config, references_only=True)
    renderer = None
    for voice in VOICES:
        folder = root / voice
        folder.mkdir(exist_ok=True)
        ref = None if design else folder / "reference.wav"
        ref_hash = None if design else references[voice]["sha256"]
        for target in (REFERENCE,) if design else LANGUAGES:
            path = folder / f"{target}.wav"
            text, seed = job(config, voice, target)
            if path.exists() or path.with_suffix(".json").exists():
                check(path, text, seed, ref_hash)
                continue
            if renderer is None:
                renderer = factory(config, "cpu", offline)
            if ref and digest(ref) != ref_hash:
                raise ValueError(f"{voice}: reference changed")
            info = render_file(renderer, text, seed, path, ref)
            save_json(path.with_suffix(".json"), dict(info, text=text, reference_sha256=ref_hash))
            print(voice, target, info["seconds"], info["synthesis_seconds"], flush=True)


def similarities(clips, embed):
    from scipy.signal import resample_poly

    vectors = [embed(resample_poly(audio, 1, 3).astype(np.float32)) for audio in clips.values()]
    matrix = cosine_matrix(vectors)
    return {name: dict(zip(clips, row.tolist())) for name, row in zip(clips, matrix)}


def rank(scores, intended, choices):
    rivals = [v for v in choices if v != intended]
    nearest = max(rivals, key=scores.get)
    # Count ties against the intended reference.
    position = 1 + sum(scores[v] >= scores[intended] for v in rivals)
    return position, nearest, scores[intended] - scores[nearest]


def trials(matrix):
    rows = []
    for voice, target in product(VOICES, LANGUAGES):
        source = voice[:2]
        scores = matrix[f"{voice}_{target}"]
        pos, nearest, margin = rank(scores, voice, VOICES)
        group = [v for v in VOICES if v[:2] == source]
        local, rival, diff = rank(scores, voice, group)
        rows.append(dict(voice=voice, source=source, target=target, cosine=scores[voice],
                         rank12=pos, nearest_other=nearest, margin12=margin,
                         rank4=local, nearest_in_group=rival, margin4=diff))
    return rows


def aggregate(rows):
    def stats(group):
        return dict(n=len(group), mean_cosine=float(np.mean([r["cosine"] for r in group])),
                    top1_12=sum(r["rank12"] == 1 for r in group),
                    top1_4=sum(r["rank4"] == 1 for r in group),
                    mean_margin12=float(np.mean([r["margin12"] for r in group])))

    if {(r["voice"], r["target"]) for r in rows} != set(product(VOICES, LANGUAGES)) or len(rows) != 36:
        raise ValueError("Incomplete or duplicate benchmark trials")
    cells = [dict(source=s, target=t, **stats([r for r in rows if (r["source"], r["target"]) == (s, t)]))
             for s, t in product(LANGUAGES, repeat=2)]
    return cells, {label: stats([r for r in rows if match is None or (r["source"] == r["target"]) == match])
                   for label, match in (("all", None), ("same", True), ("cross", False))}


def write_table(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})


def analyze(root, config, out, references_only, encoder):
    if read_json(root / "design.json") != config:
        raise ValueError("Run settings differ from supplied design")
    clips, info = collect(root, config, references_only)
    matrix = similarities(clips, encoder)
    pairs = sorted((dict(a=a, b=b, cosine=matrix[a][b]) for a, b in combinations(VOICES, 2)),
                   key=lambda r: -r["cosine"])
    out.mkdir(parents=True, exist_ok=False)
    write_table(out / "references.csv", pairs)
    print("Closest references", pairs[0], "pairs at or above", FLAG,
          sum(p["cosine"] >= FLAG for p in pairs))
    if references_only:
        return
    results = trials(matrix)
    cells, groups = aggregate(results)
    write_table(out / "trials.csv", results)
    write_table(out / "cells.csv", cells)
    write_table(out / "scores.csv", [dict(clip=k, **row) for k, row in matrix.items()])
    write_table(out / "clips.csv", [dict(clip=key, **{k: row[k] for k in
                ("seed", "seconds", "synthesis_seconds", "sha256", "reference_sha256")})
                for key, row in info.items()])
    report = dict(encoder=MODEL, revision=REVISION, dimension=512,
                  python=platform.python_version(), platform=platform.system() + "-" + platform.machine(),
                  versions={p: version(p) for p in ("torch", "transformers", "numpy", "scipy", "soundfile")},
                  design_sha256=digest(root / "design.json"),
                  groups={k: {m: round(x, 6) for m, x in v.items()} for k, v in groups.items()})
    save_json(out / "summary.json", report)
    print(json.dumps(report["groups"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["design", "screen", "render", "score"])
    parser.add_argument("--config", type=Path, default=DESIGN)
    parser.add_argument("--run", type=Path, default=Path("runs/m1.3"))
    parser.add_argument("--out", type=Path, help="Unused directory for screen or score reports")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--model-dir", type=Path, help="Local pinned WavLM checkpoint")
    args = parser.parse_args()
    config = read_json(args.config)
    validate(config)
    if args.phase in ("design", "render"):
        synthesize(args.run, config, args.phase == "design", args.offline)
    else:
        out = args.out or args.run / args.phase
        if out.exists():
            parser.error("Use a new report directory")
        analyze(args.run, config, out, args.phase == "screen", load_encoder(args.model_dir, args.offline))


if __name__ == "__main__":
    main()
