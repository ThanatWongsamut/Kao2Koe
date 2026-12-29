"""VoxCPM2 inference with a pinned local or Hub snapshot."""
import random
from pathlib import Path

import numpy as np


class Renderer:
    def __init__(self, config, device, offline):
        import torch
        from huggingface_hub import snapshot_download
        from voxcpm import VoxCPM

        path = snapshot_download(
            repo_id=config["model"],
            revision=config["revision"],
            local_files_only=offline,
            allow_patterns=["*.json", "model.safetensors", "audiovae.pth", "audiovae.safetensors"],
        )
        if device == "cpu":
            tts = mapped_cpu(Path(path))
        else:
            tts = VoxCPM(
                voxcpm_model_path=path, enable_denoiser=False, optimize=False, device=device
            ).tts_model
        self.model = tts
        self.device = str(tts.device)
        self.dtype = str(tts.config.dtype)
        self.rate = int(tts.sample_rate)
        self.config = config
        self.torch = torch

    def generate(self, text: str, seed: int, reference: Path | None = None):
        random.seed(seed)
        np.random.seed(seed)
        self.torch.manual_seed(seed)
        with self.torch.inference_mode():
            return self.model.generate(
                target_text=text,
                reference_wav_path=str(reference) if reference is not None else '',
                cfg_value=self.config["cfg_value"],
                inference_timesteps=self.config["inference_timesteps"],
                max_len=400,
                retry_badcase=False,
            ).squeeze(0).cpu().numpy()


def mapped_cpu(path):
    """Load the pinned BF16 weights directly from safetensors on constrained hosts."""
    from unittest.mock import patch

    import torch
    from safetensors.torch import load_file
    from transformers import LlamaTokenizerFast
    from voxcpm.model.voxcpm2 import AudioVAEV2, VoxCPM2Model, VoxCPMConfig

    torch.set_num_threads(min(6, torch.get_num_threads()))
    cfg = VoxCPMConfig.model_validate_json((path / "config.json").read_text())
    cfg.max_length = 1024
    tokenizer = LlamaTokenizerFast.from_pretrained(str(path), local_files_only=True)
    codec = AudioVAEV2(config=cfg.audio_vae_config)
    # In this single-process CLI, avoid filling temporary random weights. Strict
    # state loading below ensures every parameter comes from the checkpoint.
    with patch.object(torch.nn.Linear, "reset_parameters", lambda self: None), \
         patch.object(torch.nn.Embedding, "reset_parameters", lambda self: None):
        net = VoxCPM2Model(cfg, tokenizer, codec, device="cpu")
    weights = load_file(str(path / "model.safetensors"), device="cpu")
    vae = torch.load(path / "audiovae.pth", map_location="cpu", weights_only=True)
    weights.update({"audio_vae." + k: v for k, v in vae.get("state_dict", vae).items()})
    net.load_state_dict(weights, strict=True, assign=True)
    net.audio_vae.float()
    return net.eval()
