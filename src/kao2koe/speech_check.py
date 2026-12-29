"""Independent language detection and unprompted, language-specified decoding for M1.5."""
import argparse
import hashlib
from pathlib import Path
from types import MethodType

import mlx.core as mx
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from mlx_whisper import audio, decoding, whisper

from .robustness import RUN, checked_run, digest, read_json, save_json, wait_for

SMALL = "9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794"
MEDIUM = "345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1"


def attention(module, q, k, v, mask=None):
    """Only the encoder uses fused attention. No word alignment weights are needed."""
    if mask is not None:
        raise ValueError("Expected unmasked encoder")
    def heads(x):
        return x.reshape(*x.shape[:2], module.n_head, -1).transpose(0, 2, 1, 3)
    x = mx.fast.scaled_dot_product_attention(heads(q), heads(k), heads(v),
                                             scale=(q.shape[-1] // module.n_head)**-0.5)
    return x.transpose(0, 2, 1, 3).reshape(q.shape), None


def load_model(path, expected):
    import torch
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Unexpected Whisper checkpoint")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = whisper.Whisper(whisper.ModelDimensions(**state["dims"]), mx.float16)
    weights = []
    for key, tensor in state["model_state_dict"].items():
        if key == "encoder.positional_embedding":
            model.encoder._positional_embedding = mx.array(tensor.half().numpy())
            continue
        key = key.replace(".mlp.0.", ".mlp1.").replace(".mlp.2.", ".mlp2.")
        if tensor.ndim == 3:
            tensor = tensor.transpose(1, 2)
        weights.append((key, mx.array(tensor.half().contiguous().numpy())))
    # Timing alignment is unused and its default mask is not in the PyTorch state.
    weights.append(("alignment_heads", model.alignment_heads))
    model.load_weights(weights, strict=True)
    for block in model.encoder.blocks:
        block.attn.qkv_attention = MethodType(attention, block.attn)
    model.eval()
    mx.eval(model.parameters())
    return model


def read_mel(path):
    x, rate = sf.read(path)
    if rate != 48000:
        raise ValueError("Expected 48 kHz audio")
    padded = np.pad(resample_poly(x, 1, 3).astype(np.float32), (8000, 0))
    return audio.log_mel_spectrogram(audio.pad_or_trim(mx.array(padded)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--model", type=Path, default=Path.home() / ".cache/whisper/medium.pt")
    parser.add_argument("--audit", action="store_true", help="Use multilingual small for M1.6 audit")
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    grid = checked_run(args.run)
    out = args.run / ("audit" if args.audit else "whisper")
    out.mkdir(exist_ok=True)
    mx.set_cache_limit(550 * 1024**2)
    model = load_model(args.model, SMALL if args.audit else MEDIUM)
    for i in range(0, len(grid), 6):
        jobs = grid[i:i+6]
        paths = [args.run / "audio" / (j["clip"] + ".wav") for j in jobs]
        for p in paths:
            wait_for(p.with_suffix(".json"), args.wait)
        hashes = [digest(p) for p in paths]
        if hashes != [read_json(p.with_suffix(".json"))["sha256"] for p in paths]:
            raise ValueError("Audio changed")
        files = [out / p.with_suffix(".json").name for p in paths]
        if all(p.exists() for p in files):
            continue
        features = model.encoder(mx.stack([read_mel(p) for p in paths]).astype(mx.float16))
        _, probs = decoding.detect_language(model, features)
        lang = jobs[0]["target"]
        if any(j["target"] != lang for j in jobs):
            raise ValueError("Mixed language group")
        result = decoding.decode(model, features, language=lang, fp16=True, temperature=0,
                                 without_timestamps=True, sample_len=80)
        for p, h, prob, r in zip(files, hashes, probs, result, strict=True):
            if not p.exists():
                save_json(p, dict(sha256=h, transcript=r.text, detected=max(prob, key=prob.get)))
        print(i + len(jobs), jobs[-1]["clip"], result[-1].text, flush=True)


if __name__ == "__main__":
    main()
