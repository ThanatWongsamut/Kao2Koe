"""Encode the public visual phrases with SigLIP 2. No character data is read."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import numpy as np
import torch
from transformers import AutoTokenizer, SiglipTextConfig, SiglipTextModel

from kao2koe import siglip
from kao2koe.preprocess import require

TOKENIZER = {
    "tokenizer_config.json": "14afe629fe4959b9e0d51e1852b8d9f7ad074f90a1a7125a4fcdd17f06e78fc8",
    "tokenizer.json": "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
}
UPSTREAM = "fe0e601c625e69eed8e73500d39e9b6164403fe03db8048e87913c3cefbbb3fe"
BASE = f"https://huggingface.co/{siglip.MODEL}/resolve/{siglip.REVISION}/"


def text_weights(client, vision):
    # Keep the text prefix in RAM. Hash it with the unmodified vision payload
    # from M2.3 to verify Google's full pinned file before accessing tensors.
    n = siglip.VISION_START
    prefix = bytearray()
    with client.stream("GET", BASE + "model.safetensors", headers={"Range": f"bytes=0-{n-1}"}) as r:
        require(r.status_code == 206, "expected a byte range")
        for block in r.iter_bytes():
            prefix.extend(block)
    require(len(prefix) == n, "incomplete text weights")
    digest = sha256(prefix)
    with (vision / "model.safetensors").open("rb") as f:
        f.seek(int.from_bytes(f.read(8), "little"), 1)
        for block in iter(lambda: f.read(1024**2), b""):
            digest.update(block)
    require(digest.hexdigest() == UPSTREAM, "upstream checkpoint digest mismatch")
    index = json.loads(prefix[8:siglip.HEADER_SIZE])
    weights = {}
    for key, tensor in index.items():
        if key.startswith("text_model."):
            start, end = tensor["data_offsets"]
            require(tensor["dtype"] == "F32", "expected FP32 tensors")
            weights[key.removeprefix("text_model.")] = torch.frombuffer(
                prefix, dtype=torch.float32, offset=siglip.HEADER_SIZE + start,
                count=(end - start) // 4).reshape(tensor["shape"])
    return weights


def build(vision, out):
    require(not out.exists(), "choose a new bank path")
    siglip.verify(vision)
    bank = Path(__file__).with_name("bank.json").read_bytes()
    phrases = [s for d in json.loads(bank)["directions"] for s in d["visual"]]
    with TemporaryDirectory() as tmp, httpx.Client(
        follow_redirects=True, timeout=180, headers={"Accept-Encoding": "identity"}
    ) as client:
        for name, expected in TOKENIZER.items():
            data = client.get(BASE + name).raise_for_status().content
            require(sha256(data).hexdigest() == expected, "unexpected tokenizer")
            (Path(tmp) / name).write_bytes(data)
        tokenizer = AutoTokenizer.from_pretrained(tmp, local_files_only=True)
        tokens = tokenizer(phrases, padding="max_length", max_length=64, return_tensors="pt")
        weights = text_weights(client, vision)
    config = SiglipTextConfig.from_pretrained(vision, local_files_only=True)
    with torch.device("meta"):
        tower = SiglipTextModel(config)
    tower.load_state_dict(weights, strict=True, assign=True)
    tower.eval().requires_grad_(False)
    with torch.inference_mode():
        encoded = tower(input_ids=tokens.input_ids, position_ids=torch.arange(64)[None, :]).pooler_output
        unit = torch.nn.functional.normalize(encoded, dim=-1).numpy()
    require(unit.shape == (len(phrases), siglip.WIDTH) and np.isfinite(unit).all(), "bad phrase vectors")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        np.savez(f, vectors=unit, revision=siglip.REVISION, bank_sha256=sha256(bank).hexdigest())
    print(out, unit.shape, sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.model, args.out)
