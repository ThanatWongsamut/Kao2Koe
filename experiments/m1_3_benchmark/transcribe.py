"""Optional independent Whisper check on the 48 synthetic benchmark files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import unicodedata

import torch
import whisper

MEDIUM = "345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1"


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFC", text).casefold()
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def load(path):
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            hasher.update(chunk)
    if hasher.hexdigest() != MEDIUM:
        raise ValueError("Expected the multilingual Whisper medium checkpoint")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model = whisper.Whisper(whisper.ModelDimensions(**weights["dims"]))
    model.load_state_dict(weights["model_state_dict"])
    return model.eval()


@torch.inference_mode()
def inspect(model, path, language, script):
    audio = torch.from_numpy(whisper.load_audio(str(path)))
    padded = torch.nn.functional.pad(audio, (8000, 0))
    mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(padded))
    features = model.encoder(mel.unsqueeze(0))[0]
    _, probs = model.detect_language(features)
    detected = max(probs, key=probs.get)
    options = whisper.DecodingOptions(language=language, fp16=False, without_timestamps=True,
                                      temperature=0, sample_len=80)
    text = whisper.decode(model, features, options).text
    return detected, int(normalized(text) == normalized(script)), text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/m1.3"))
    parser.add_argument("--model", type=Path, default=Path.home() / ".cache/whisper/medium.pt")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    config = json.loads((args.run / "design.json").read_text(encoding="utf-8"))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = load(args.model)
    output = args.out or args.run / "transcripts.csv"
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["clip", "expected", "detected", "exact", "transcript"])
        for voice in sorted(config["voices"]):
            for role in ("reference", "th", "en", "ja"):
                path = args.run / voice / f"{role}.wav"
                info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
                    raise ValueError(f"Audio changed at {path}")
                is_ref = role == "reference"
                lang = voice[:2] if is_ref else role
                script = config["stories" if is_ref else "lines"][lang]
                clip = voice if is_ref else f"{voice}_{role}"
                result = inspect(model, path, lang, script)
                writer.writerow([clip, lang, *result])
                stream.flush()
                print(clip, *result, flush=True)


if __name__ == "__main__":
    main()
