"""M1.4 paired ECAPA-TDNN and WavLM evaluation on the frozen M1.3 recordings."""
import argparse
import csv
from importlib.metadata import version
from itertools import product
from pathlib import Path
import platform

import numpy as np

from .benchmark import (DESIGN, LANGUAGES, VOICES, aggregate, collect, rank, read_json,
                        save_json, similarities, trials, validate, write_table)
from .pilot import digest

MODEL = "speechbrain/spkrec-ecapa-voxceleb"
REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
CHECKPOINT = "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2"
BASELINE = {
    "design.json": "ae53b3178fe209de694132bd27dadf71ffdac15a13f2f92f8dee2250c4bdc09b",
    "clips.csv": "371bc1933dc02d24bedb1ce1a8e71f5838b4647fe83770926cb3564020de47f9",
    "scores.csv": "3a0fb6ef8a7486a538146fcc2b46cbf7340c0a4474ec4f8c050f432203503a33",
}


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def frozen_inputs(run):
    for name, expected in BASELINE.items():
        if digest(DESIGN.with_name(name)) != expected:
            raise ValueError(f"M1.3 baseline changed: {name}")
    config = read_json(DESIGN)
    validate(config)
    if read_json(run / "design.json") != config:
        raise ValueError("Expected the M1.3 design")
    clips, metadata = collect(run, config)
    expected = {r["clip"]: r["sha256"] for r in read_table(DESIGN.with_name("clips.csv"))}
    if {k: r["sha256"] for k, r in metadata.items()} != expected:
        raise ValueError("Recordings differ from the published M1.3 manifest")
    return clips


def load_ecapa(path=None, offline=False):
    import torch
    from speechbrain.lobes.features import Fbank
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
    from speechbrain.processing.features import InputNormalization

    if path is None:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(MODEL, "embedding_model.ckpt", revision=REVISION,
                                     local_files_only=offline))
    if digest(path) != CHECKPOINT:
        raise ValueError("Unexpected ECAPA checkpoint")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    # Match the pinned hyperparams.yaml and SpeechBrain encode_batch(normalize=False).
    features = Fbank(n_mels=80).eval()
    normalize = InputNormalization(norm_type="sentence", std_norm=False).eval()
    model = ECAPA_TDNN(input_size=80, channels=[1024, 1024, 1024, 1024, 3072],
                       kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1],
                       attention_channels=128, lin_neurons=192)
    state = torch.load(path, weights_only=True, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()

    @torch.inference_mode()
    def encode(audio):
        lengths = torch.ones(1)
        x = normalize(features(torch.from_numpy(audio)[None, :]), lengths)
        embedding = model(x, lengths)
        if tuple(embedding.shape) != (1, 1, 192):
            raise ValueError("Unexpected ECAPA embedding shape")
        return embedding[0, 0].numpy()

    return encode


def read_matrix(path):
    rows = read_table(path)
    return {r["clip"]: {k: float(v) for k, v in r.items() if k != "clip"} for r in rows}


def paired_rows(wavlm, ecapa):
    rows = []
    for a, b in zip(trials(wavlm), trials(ecapa), strict=True):
        voice, target = a["voice"], a["target"]
        row = dict(voice=voice, source=voice[:2], target=target)
        for model, trial in (("wavlm", a), ("ecapa", b)):
            row[model + "_winner"] = voice if trial["rank12"] == 1 else trial["nearest_other"]
            for key in ("cosine", "rank12", "nearest_other", "margin12", "rank4", "nearest_in_group", "margin4"):
                row[model + "_" + key] = trial[key]
        rows.append(row)
    return rows


def agreement(rows):
    outcomes = {"both_correct": 0, "wavlm_only": 0, "ecapa_only": 0, "both_missed": 0}
    for r in rows:
        a, b = r["wavlm_rank12"] == 1, r["ecapa_rank12"] == 1
        key = {(True, True): "both_correct", (True, False): "wavlm_only",
               (False, True): "ecapa_only", (False, False): "both_missed"}[a, b]
        outcomes[key] += 1
    outcomes["same_winner"] = sum(r["wavlm_winner"] == r["ecapa_winner"] for r in rows)
    return outcomes


def compare(wavlm, ecapa):
    rows = paired_rows(wavlm, ecapa)
    cells = [dict(source=s, target=t, n=4) for s, t in product(LANGUAGES, repeat=2)]
    summary = {}
    for name, matrix in (("wavlm", wavlm), ("ecapa", ecapa)):
        scored, groups = aggregate(trials(matrix))
        for cell, values in zip(cells, scored, strict=True):
            for key in ("top1_12", "top1_4", "mean_cosine", "mean_margin12"):
                cell[name + "_" + key] = values[key]
        summary[name] = {g: {k: round(v, 6) for k, v in values.items()}
                         for g, values in groups.items()}
    summary["paired"] = {label: agreement([r for r in rows if same is None or
                                          (r["source"] == r["target"]) == same])
                         for label, same in (("all", None), ("same", True), ("cross", False))}
    return rows, cells, summary


def output_matches(wavlm, ecapa):
    """Use only renders. Match each query against all voices in a different language."""
    pairs = []
    for src, dst, voice in product(LANGUAGES, LANGUAGES, VOICES):
        if src == dst:
            continue
        query = f"{voice}_{src}"
        row = dict(query=query, candidate_language=dst)
        for label, matrix in (("wavlm", wavlm), ("ecapa", ecapa)):
            scores = {v: matrix[query][f"{v}_{dst}"] for v in VOICES}
            position, rival, gap = rank(scores, voice, VOICES)
            row[label + "_winner"] = voice if position == 1 else rival
            row[label + "_rank"] = position
            row[label + "_margin"] = gap
        pairs.append(row)
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/m1.3"))
    parser.add_argument("--checkpoint", type=Path, help="Pinned embedding_model.ckpt")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs/m1.4"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new results directory")
    clips = frozen_inputs(args.run)
    wavlm = read_matrix(DESIGN.with_name("scores.csv"))
    ecapa = similarities(clips, load_ecapa(args.checkpoint, args.offline))
    rows, cells, results = compare(wavlm, ecapa)
    matches = output_matches(wavlm, ecapa)
    report = dict(encoder=MODEL, revision=REVISION, checkpoint_sha256=CHECKPOINT,
                  dimension=192, m13_sha256=BASELINE, python=platform.python_version(),
                  platform=platform.system() + "-" + platform.machine(), device="cpu",
                  versions={p: version(p) for p in ("torch", "torchaudio", "speechbrain",
                                                    "numpy", "scipy", "soundfile")},
                  **results, output_only=dict(n=len(matches), **{
                      k: sum(r[k + "_rank"] == 1 for r in matches) for k in ("wavlm", "ecapa")}))
    args.out.mkdir(parents=True)
    write_table(args.out / "scores.csv", [dict(clip=k, **v) for k, v in ecapa.items()])
    write_table(args.out / "trials.csv", rows)
    write_table(args.out / "cells.csv", cells)
    write_table(args.out / "output_matches.csv", matches)
    save_json(args.out / "summary.json", report)
    print("Paired results", report["paired"])


if __name__ == "__main__":
    main()
