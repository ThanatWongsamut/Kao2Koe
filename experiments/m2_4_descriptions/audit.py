"""Optional Apple silicon check of the three synthetic M2.4 smoke-test clips."""

import argparse
import json
from pathlib import Path

from kao2koe.pilot import digest
from kao2koe.preprocess import require
from kao2koe.speech_check import SMALL, MEDIUM, decoding, load_model, mx, read_mel


def audit(root, small, medium):
    clips = json.loads((root / "clips.json").read_text())["clips"]
    results = {}
    for name, path, expected in (("small", small, SMALL), ("medium", medium, MEDIUM)):
        model = load_model(path, expected)
        results[name] = {}
        for lang in ("th", "en", "ja"):
            wav = root / f"{lang}.wav"
            require(digest(wav) == clips[lang]["sha256"], "changed audio")
            features = model.encoder(mx.stack([read_mel(wav)]).astype(mx.float16))
            _, probs = decoding.detect_language(model, features)
            decoded = decoding.decode(model, features, language=lang, fp16=True, temperature=0,
                                      without_timestamps=True, sample_len=80)
            results[name][lang] = dict(detected=max(probs[0], key=probs[0].get),
                                       transcript=decoded[0].text)
        del model
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--small", type=Path, required=True)
    parser.add_argument("--medium", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.small, args.medium), ensure_ascii=False, indent=2))
