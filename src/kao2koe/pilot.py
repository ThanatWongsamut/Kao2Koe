"""Design a voice once, then read three lines from the saved WAV."""
import argparse
import hashlib
import json
import platform
import re
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf

from .voxcpm2 import Renderer

LANGUAGES = ("th", "en", "ja")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(cfg):
    if cfg["model"] != "openbmb/VoxCPM2" or not re.fullmatch("[0-9a-f]{40}", cfg["revision"]):
        raise ValueError("Use a pinned VoxCPM2 revision.")
    if set(cfg["lines"]) != set(LANGUAGES) or cfg["reference_language"] not in LANGUAGES:
        raise ValueError("Expected th, en and ja.")
    for text in [cfg["voice_design"], cfg["reference_text"], *cfg["lines"].values()]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty prompt.")
    if not 0 <= cfg["seed"] <= 2**32 - 4:
        raise ValueError("Seed outside uint32 range.")


def measure(wav, rate, *, record_quiet=False):
    x = np.asarray(wav, dtype=np.float64)
    if x.ndim != 1 or rate != 48000 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono 48 kHz audio.")
    duration = len(x) / rate
    if not 0.6 <= duration <= 20:
        raise ValueError(f"Unexpected duration: {duration:.2f}s")
    rms = np.sqrt(np.mean(x ** 2))
    if rms == 0 or (rms < 0.001 and not record_quiet):
        raise ValueError("Silent or near-silent audio.")
    return {**({"near_silent": True} if rms < 0.001 else {}),
            "seconds": round(duration, 3), "peak": round(float(np.max(np.abs(x))), 6),
            "rms_dbfs": round(float(20 * np.log10(rms)), 2)}


def render_file(renderer, text, seed, path, reference=None):
    start = time.perf_counter()
    x = renderer.generate(text, seed, reference)
    stats = measure(x, renderer.rate)
    gain = min(1.0, 0.98 / float(np.max(np.abs(x))))
    sf.write(path, x * gain, renderer.rate, subtype="PCM_24")
    samples, rate = sf.read(path)
    return dict(measure(samples, rate), sample_rate=rate, seed=seed,
                synthesis_seconds=round(time.perf_counter() - start, 2),
                file=path.name, sha256=digest(path), raw_peak=stats["peak"], gain=gain)


def run(phase, config, out, device, offline, factory=Renderer):
    validate(config)
    metadata = out / "reference.json"
    if phase == "design":
        out.mkdir(parents=True, exist_ok=False)
        ref = None
        jobs = [("reference", f'({config["voice_design"]}){config["reference_text"]}')]
    else:
        ref = out / "reference.wav"
        saved = json.loads(metadata.read_text(encoding="utf-8"))
        if saved["config"] != config or saved["clips"]["reference"]["sha256"] != digest(ref):
            raise ValueError("Reference or configuration changed since design.")
        jobs = [(lang, config["lines"][lang]) for lang in LANGUAGES]
        if any((out / f"{lang}.wav").exists() for lang in LANGUAGES):
            raise FileExistsError("Use a fresh run directory to avoid replacing audio.")
    renderer = factory(config, device, offline)
    report = {"phase": phase, "config": config, "device": renderer.device,
              "dtype": renderer.dtype, "python": platform.python_version(),
              "platform": platform.system() + "-" + platform.machine(),
              "reference_sha256": digest(ref) if ref else None, "clips": {}}
    if factory is Renderer:
        report["versions"] = {p: version(p) for p in
                              ("voxcpm", "torch", "numpy", "soundfile", "transformers", "huggingface-hub")}
    for i, (label, text) in enumerate(jobs, start=int(ref is not None)):
        if ref and digest(ref) != report["reference_sha256"]:
            raise ValueError("Reference changed during synthesis.")
        info = render_file(renderer, text, config["seed"] + i, out / f"{label}.wav", ref)
        report["clips"][label] = info
        print(label, info, flush=True)
    target = metadata if phase == "design" else out / "results.json"
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["design", "render"])
    parser.add_argument("--config", type=Path, default=Path("experiments/m1_voice_identity/pilot.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/m1.1"))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    run(args.phase, json.loads(args.config.read_text(encoding="utf-8")),
        args.out, args.device, args.offline)


if __name__ == "__main__":
    main()
