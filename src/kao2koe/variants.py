"""Repeat a line using a different seed or delivery instruction."""
import argparse
import json
from pathlib import Path
import re

from .pilot import LANGUAGES, Renderer, digest, render_file
from .verify import verify


def prompt(config, name, settings):
    lang, seed, instruction, *replacement = settings
    if lang not in LANGUAGES or not re.fullmatch(lang + r"[0-9]+", name):
        raise ValueError("Use a language code followed by digits for a variant ID.")
    text = replacement[0] if replacement else config["lines"][lang]
    if len(replacement) > 1 or not text.strip():
        raise ValueError("Supply at most one non-empty replacement line.")
    return lang, seed, f"({instruction}){text}" if instruction else text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", help="One or more keys from variants.json")
    parser.add_argument("--variants", type=Path, default=Path("experiments/m1_voice_identity/variants.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/m1.1"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    folder = args.out
    verify(folder)
    choices = json.loads(args.variants.read_text(encoding="utf-8"))
    run = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    ref = folder / "reference.wav"
    jobs = {}
    for name in args.names:
        if name not in choices:
            parser.error(f"Unknown variant: {name}")
        jobs[name] = prompt(run["config"], name, choices[name])
        if any((folder / f"{name}.{ext}").exists() for ext in ("wav", "json")):
            parser.error(f"{name} already exists. Use a new variant ID.")
    renderer = Renderer(run["config"], run["device"], args.offline)
    for name, (lang, seed, text) in jobs.items():
        if digest(ref) != run["reference_sha256"]:
            raise ValueError("Reference changed during synthesis.")
        path = folder / f"{name}.wav"
        info = render_file(renderer, text, seed, path, ref)
        info.update(text=text, language=lang, reference_sha256=run["reference_sha256"])
        path.with_suffix(".json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(name, info, flush=True)


if __name__ == "__main__":
    main()
