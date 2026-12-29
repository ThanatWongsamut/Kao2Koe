"""M1.2 speaker-embedding comparisons for a verified M1.1 run."""
import argparse
import csv
import hashlib
import json
from importlib.metadata import version
from itertools import combinations
import platform
from pathlib import Path

import numpy as np
import soundfile as sf

from .pilot import digest, measure
from .variants import prompt
from .verify import verify

MODEL = "microsoft/wavlm-base-plus-sv"
REVISION = "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
FILES = {
    "pytorch_model.bin": "e906bce2fa42fb497a1d1a9ecf81548adb7e03b12a5644e32d2f42f0d6500fad",
    "config.json": "c6ac8c0ce55b18d4612677931036fe5ce78093e87361c552a173f00a0bb07514",
    "preprocessor_config.json": "99272fe8ccfab114b68b478681ea47ee3a1ce62bb788cb92dd6e4f69fb1f1da2",
}
PANELS = {"first": ("th", "en", "ja"), "listening": ("th7", "en", "ja")}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_audio(path, row, *, record_quiet=False):
    if row["file"] != path.name or digest(path) != row["sha256"]:
        raise ValueError(f"{path.name}: wrong file or hash")
    samples, rate = sf.read(path)
    stats = measure(samples, rate, record_quiet=record_quiet)
    if (row["sample_rate"] != rate or sf.info(path).subtype != "PCM_24"
            or stats["peak"] >= 1 or any(row[k] != v for k, v in stats.items())):
        raise ValueError(f"{path.name}: invalid audio or measurements")
    return samples


def load_clips(folder, variants=None, controls=None, control_spec=None):
    clips = verify(folder)
    baseline = read_json(folder / "results.json")
    config = baseline["config"]
    if variants:
        for name, settings in read_json(variants).items():
            expected = prompt(config, name, settings)
            row = read_json(folder / f"{name}.json")
            if (row["reference_sha256"] != baseline["reference_sha256"]
                    or (row["language"], row["seed"], row["text"]) != expected):
                raise ValueError(f"{name}: wrong reference, seed or prompt")
            clips[name] = checked_audio(folder / f"{name}.wav", row)
    if controls:
        seen = {baseline["reference_sha256"]}
        choices = read_json(control_spec)
        if set(choices) != set("abcd"):
            raise ValueError("Expected control IDs a, b, c, d")
        for name, params in choices.items():
            if set(params) - {"seed", "voice_design"}:
                raise ValueError("Only seed and voice design may change")
            control = controls / name
            meta = read_json(control / "reference.json")
            row = meta["clips"]["reference"]
            if (meta["phase"] != "design" or meta["config"] != {**config, **params}
                    or row["seed"] != params["seed"] or row["sha256"] in seen):
                raise ValueError(f"Control {name}: wrong settings or duplicate recording")
            seen.add(row["sha256"])
            clips[f"control_{name}"] = checked_audio(control / "reference.wav", row)
    return clips


def load_encoder(path, offline):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

    torch.set_num_threads(min(4, torch.get_num_threads()))
    if path is None:
        path = Path(snapshot_download(MODEL, revision=REVISION,
                                     allow_patterns=list(FILES), local_files_only=offline))
    for filename, expected in FILES.items():
        with (path / filename).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"Unrecognized checkpoint file: {filename}")
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(path, local_files_only=True)
    model, info = WavLMForXVector.from_pretrained(
        path, local_files_only=True, use_safetensors=False, weights_only=True,
        output_loading_info=True,
    )
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs")):
        raise ValueError(f"Incomplete model load: {info}")
    model.eval()

    @torch.inference_mode()
    def embed(audio):
        inputs = extractor(audio, sampling_rate=16000, return_tensors="pt")
        vector = model(**inputs).embeddings[0].cpu().numpy()
        if vector.shape != (512,):
            raise ValueError("Unexpected speaker vector dimension")
        return vector
    return embed


def cosine_matrix(vectors):
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Expected a finite matrix of embeddings")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Empty speaker embedding")
    unit = x / norms
    return np.clip(unit @ unit.T, -1.0, 1.0)


def evaluate(clips, embed):
    from scipy.signal import resample_poly

    # Encode one utterance per call so padding cannot affect temporal pooling.
    audio = {k: resample_poly(x, 1, 3).astype(np.float32) for k, x in clips.items()}
    if any(len(audio[k]) < 32000 for k in PANELS["first"] + ("reference",)):
        raise ValueError("Two-second sensitivity check needs longer baseline clips")
    full = cosine_matrix([embed(x) for x in audio.values()])
    # Use only files long enough for two seconds of real audio. Never pad a short take.
    cropped = {k: x[len(x)//2 - 16000:len(x)//2 + 16000]
               for k, x in audio.items() if len(x) >= 32000}
    center = cosine_matrix([embed(x) for x in cropped.values()])
    return {"full": (list(audio), full), "center_2s": (list(cropped), center)}


def summary(names, matrix):
    index = {name: i for i, name in enumerate(names)}

    def score(a, b):
        return float(matrix[index[a], index[b]])

    result = {}
    for label, panel in PANELS.items():
        if not set(panel).issubset(names):
            continue
        refs = [score("reference", x) for x in panel]
        pairs = [score(a, b) for a, b in combinations(panel, 2)]
        result[label] = {
            "clips": panel,
            "mean_reference": round(float(np.mean(refs)), 6),
            "mean_between_outputs": round(float(np.mean(pairs)), 6),
        }
        for group, (a, b) in {"same_brief": ("control_a", "control_b"),
                              "changed_brief": ("control_c", "control_d")}.items():
            if {a, b}.issubset(index):
                result[label][f"margin_vs_{group}"] = {
                    x: round(score(x, "reference") - max(score(x, a), score(x, b)), 6)
                    for x in panel
                }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("runs/m1.1"))
    parser.add_argument("--variants", type=Path, help="M1.1 variants JSON, requires all listed takes")
    parser.add_argument("--controls", type=Path, help="Folder with references a through d")
    parser.add_argument("--control-spec", type=Path,
                        default=Path("experiments/m1_2_similarity/controls.json"))
    parser.add_argument("--model-dir", type=Path, help="Local copy of the pinned WavLM snapshot")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs/m1.2"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose an unused output directory.")
    clips = load_clips(args.pilot, args.variants, args.controls, args.control_spec)
    matrices = evaluate(clips, load_encoder(args.model_dir, args.offline))
    inputs = {k: args.pilot / f"{k}.wav" for k in clips}
    if args.controls:
        for label in "abcd":
            inputs["control_" + label] = args.controls / label / "reference.wav"
    report = {"encoder": MODEL, "revision": REVISION, "dimension": 512,
              "runtime": f"Python {platform.python_version()} / {platform.system()} {platform.machine()} / CPU",
              "input_sha256": {k: digest(p) for k, p in inputs.items()},
              "versions": {p: version(p) for p in ("torch", "transformers", "numpy", "scipy", "soundfile")},
              "duration_s": {k: round(len(v) / 48000, 3) for k, v in clips.items()},
              "reference_sha256": digest(args.pilot / "reference.wav")}
    args.out.mkdir(parents=True)
    for key, (names, matrix) in matrices.items():
        report[key] = summary(names, matrix)
        with (args.out / f"{key}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["clip", *names])
            for name, row in zip(names, matrix, strict=True):
                writer.writerow([name, *(f"{x:.6f}" for x in row)])
    output = json.dumps(report, indent=2) + "\n"
    (args.out / "summary.json").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
