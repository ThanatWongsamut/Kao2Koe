"""Fetch and load only the frozen vision encoder from Google's fixed-size SigLIP 2."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .preprocess import require

MODEL = "google/siglip2-base-patch16-512"
REVISION = "a89f5c5093f902bf39d3cd4d81d2c09867f0724b"
WIDTH = 768
FILES = {
    "config.json": "a15bc39fbcd92498dea6d5d3cb2b0d8b9ba389d6a3f2b565ea66128a2d141934",
    "preprocessor_config.json": "63ff380d3e424f93e6fbca5cc8e74eeed882e96fd6be2b7728aed308f3ad1513",
    "model.safetensors": "690cc81acc8f6c80c8c9d549cd0f55000105e4c52dfa570fcc4f4994437b079f",
}
# Byte ranges in this one pinned upstream file. All vision tensors are contiguous.
HEADER_SIZE = 49_024
HEADER_SHA = "576395d4000a8abc31c97c5110dd80b601c7dd3ca33431279f79449890e8fc45"
VISION_START = 1_129_264_008
FILE_SIZE = 1_503_344_520


def vision_header(header):
    """Rebase the pinned safetensors index, leaving all FP32 weight bytes intact."""
    require(sha256(header).hexdigest() == HEADER_SHA, "unexpected upstream tensor index")
    index = {}
    for key, tensor in json.loads(header[8:]).items():
        if key.startswith("vision_model."):
            tensor["data_offsets"] = [n - (VISION_START - HEADER_SIZE)
                                      for n in tensor["data_offsets"]]
            index[key.removeprefix("vision_model.")] = tensor
    payload = json.dumps(index, sort_keys=True, separators=(",", ":")).encode()
    payload += b" " * (-len(payload) % 8)
    return len(payload).to_bytes(8, "little") + payload


def verify(root):
    for name, expected in FILES.items():
        with (root / name).open("rb") as stream:
            require(file_digest(stream, "sha256").hexdigest() == expected, f"wrong digest for {name}")


def fetch(out):
    import httpx

    require(not out.exists(), "use a fresh model directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"
    with TemporaryDirectory(dir=out.parent) as tmp, httpx.Client(
        follow_redirects=True, timeout=90, headers={"Accept-Encoding": "identity"}
    ) as client:
        stage = Path(tmp) / "model"
        stage.mkdir()
        for config in ("config.json", "preprocessor_config.json"):
            (stage / config).write_bytes(client.get(url + config).raise_for_status().content)
        weights = url + "model.safetensors"
        with client.stream("GET", weights, headers={"Range": f"bytes=0-{HEADER_SIZE-1}"}) as r:
            require(r.status_code == 206, "server did not return a tensor index range")
            header = vision_header(r.read())
        with client.stream("GET", weights, headers={"Range": f"bytes={VISION_START}-{FILE_SIZE-1}"}) as r:
            require(r.status_code == 206, "server did not return the vision range")
            with (stage / "model.safetensors").open("wb") as target:
                target.write(header)
                for chunk in r.iter_bytes():
                    target.write(chunk)
        verify(stage)
        stage.rename(out)


class Encoder:
    def __init__(self, root, device):
        import torch
        import transformers
        from safetensors.torch import load_file
        from transformers import SiglipImageProcessorPil, SiglipVisionConfig, SiglipVisionModel

        verify(root)
        self.processor = SiglipImageProcessorPil.from_pretrained(root, local_files_only=True)
        config = SiglipVisionConfig.from_pretrained(root, local_files_only=True)
        self.model = SiglipVisionModel(config)
        self.model.load_state_dict(load_file(root / "model.safetensors"), strict=True)
        self.model.eval().requires_grad_(False).to(device)
        self.device = device
        self.metadata = dict(model=MODEL, revision=REVISION, files=FILES, device=device,
                             torch=torch.__version__, transformers=transformers.__version__,
                             pooling="pooler_output", dtype="float32", width=WIDTH,
                             parameters=sum(p.numel() for p in self.model.parameters()))

    def __call__(self, images):
        import torch

        with torch.inference_mode():
            # M2.2 has already sized every RGB view. Use checkpoint rescaling and normalization.
            pixels = self.processor(images=images, do_resize=False, return_tensors="pt").pixel_values
            output = self.model(pixel_values=pixels.to(self.device))
            return output.pooler_output.float().cpu().numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    fetch(parser.parse_args().out)
