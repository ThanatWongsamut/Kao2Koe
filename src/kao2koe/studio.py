"""Local casting preview. Rank hand-authored directions, then reuse a synthetic voice."""
from __future__ import annotations

import argparse
import re
import threading
from pathlib import Path
from uuid import uuid4

from .benchmark import VOICES, collect, read_json, save_json, validate
from .pilot import LANGUAGES, digest, render_file
from .voxcpm2 import Renderer

CLIP = "openai/clip-vit-large-patch14"
CLIP_REV = "8d052a0f05efbaefbc9e8786ba291cfdf93e5bff"
VOX_REV = "32279effe8c19989596f05d353d1447f51d9e915"
# Creative directions for the M1.3 bank. The model sees the visual cue only.
DIRECTIONS = {
    "th1": ("Weathered storyteller", "a weathered storyteller in a nostalgic scene"),
    "th2": ("Airy optimist", "a playful dreamer in a soft pastel scene"),
    "th3": ("Steady announcer", "a composed presenter with a formal, confident pose"),
    "th4": ("Lively companion", "an animated companion with a mischievous grin"),
    "en1": ("Warm guide", "a gentle guide in warm light with a reassuring smile"),
    "en2": ("Bright spark", "an exuberant explorer in a colorful action scene"),
    "en3": ("Gravelly narrator", "a solemn narrator in a dark dramatic scene"),
    "en4": ("Quick wit", "a sharp-witted adventurer with a cheeky expression"),
    "ja1": ("Raspy sage", "a mysterious sage surrounded by ancient books"),
    "ja2": ("Bell-like lead", "a radiant hero in a whimsical magical scene"),
    "ja3": ("Low, rough guardian", "a battle-worn guardian in rugged armor"),
    "ja4": ("Calm protagonist", "a calm, determined protagonist in a modern setting"),
}


class ImageRanker:
    def __init__(self, offline):
        from transformers import CLIPImageProcessor, CLIPModel, CLIPProcessor, CLIPTokenizer
        options = dict(revision=CLIP_REV, local_files_only=offline)
        self.processor = CLIPProcessor(image_processor=CLIPImageProcessor(),
                                       tokenizer=CLIPTokenizer.from_pretrained(CLIP, **options))
        self.model = CLIPModel.from_pretrained(CLIP, **options).eval()

    def __call__(self, images):
        import torch
        texts = ["A character portrait of " + DIRECTIONS[v][1] for v in VOICES]
        batch = self.processor(images=images, text=texts, padding=True, return_tensors="pt")
        with torch.inference_mode():
            return self.model(**batch).logits_per_image.mean(0).tolist()


def _image(image):
    from PIL import ImageOps
    if image is None or image.width * image.height > 24_000_000:
        raise ValueError("Supply a portrait or sheet up to 24 megapixels.")
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((1024, 1024))
    # Preserve sheet edges through the center crop used by CLIP.
    side = max(image.size)
    return ImageOps.pad(image, (side, side), color="#eeeeee")


class Studio:
    """One local operator. Only the synthetic bank supplies speech references."""
    def __init__(self, bank, store, *, offline=True, ranker=None, renderer=None):
        self.bank, self.store = Path(bank), Path(store)
        self.config = read_json(self.bank / "design.json")
        validate(self.config)
        if (self.config["model"], self.config["revision"]) != ("openbmb/VoxCPM2", VOX_REV):
            raise ValueError("Use a pinned M1.3 bank.")
        _, self.info = collect(self.bank, self.config)
        self.store.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.offline = offline
        self._ranker, self._renderer = ranker, renderer
        self._lock = threading.Lock()

    def cast(self, portrait, sheet=None):
        images = [_image(x) for x in (portrait, sheet) if x is not None]
        if not images:
            raise ValueError("Add a portrait or a character sheet.")
        with self._lock:
            if self._ranker is None:
                self._ranker = ImageRanker(self.offline)
            scores = self._ranker(images)
        if len(scores) != len(VOICES):
            raise ValueError("Invalid direction scores.")
        return sorted(VOICES, key=dict(zip(VOICES, scores)).get, reverse=True)[:3]

    def _checked(self, voice, target=None):
        if voice not in VOICES or (target is not None and target not in LANGUAGES):
            raise ValueError("Unknown voice or language.")
        key = voice if target is None else f"{voice}_{target}"
        path = self.bank / voice / self.info[key]["file"]
        if digest(path) != self.info[key]["sha256"]:
            raise ValueError("Bank audio changed. Restore the original bank.")
        return path

    def audition(self, voice, language):
        if language not in LANGUAGES:
            raise ValueError("Choose th, en or ja.")
        return self._checked(voice, language)

    def save(self, voice, name):
        name = name.strip()
        if not name.isprintable() or not 1 <= len(name) <= 60:
            raise ValueError("Enter a name of 1–60 printable characters.")
        source = self._checked(voice)
        key = uuid4().hex
        folder = self.store / key
        folder.mkdir(mode=0o700)
        reference = folder / "reference.wav"
        reference.write_bytes(source.read_bytes())
        if digest(reference) != self.info[voice]["sha256"]:
            raise ValueError("Reference changed while saving.")
        save_json(folder / "identity.json", dict(
            id=key, name=name, voice=voice, origin="synthetic M1.3 bank",
            reference_sha256=digest(reference), transcript=self.config["stories"][voice[:2]],
            reference_seed=self.info[voice]["seed"], language=voice[:2],
            **self.settings()))
        return key

    def settings(self):
        return {k: self.config[k] for k in ("model", "revision", "cfg_value", "inference_timesteps")}

    def identities(self):
        return {p.parent.name: read_json(p)["name"] for p in sorted(self.store.glob("*/identity.json"))
                if re.fullmatch("[0-9a-f]{32}", p.parent.name)}

    def speak(self, key, language, text, seed=42):
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key):
            raise ValueError("Select a saved identity.")
        if language not in LANGUAGES or type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Expected th, en or ja and an unsigned 32-bit seed.")
        text = text.strip()
        if not 1 <= len(text) <= 120 or not text.isprintable():
            raise ValueError("Enter one line of 1–120 printable characters.")
        folder = self.store / key
        meta = read_json(folder / "identity.json")
        ref = folder / "reference.wav"
        if (meta["id"] != key or digest(ref) != meta["reference_sha256"]
                or any(meta[k] != v for k, v in self.settings().items())):
            raise ValueError("Identity, reference or generation settings changed.")
        out = folder / (uuid4().hex + ".wav")
        with self._lock:
            if self._renderer is None:
                self._renderer = Renderer(self.config, "cpu", self.offline)
            info = render_file(self._renderer, text, seed, out, ref)
        save_json(out.with_suffix(".json"), dict(**info, identity=key, language=language,
                  text=text, reference_sha256=meta["reference_sha256"], **self.settings()))
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=Path("runs/m1.3"))
    parser.add_argument("--store", type=Path, default=Path("runs/studio"))
    parser.add_argument("--download", action="store_true", help="Allow pinned model downloads")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    from .studio_ui import launch
    launch(Studio(args.bank, args.store, offline=not args.download), args.port)


if __name__ == "__main__":
    main()
