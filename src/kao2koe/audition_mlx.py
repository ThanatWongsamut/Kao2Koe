"""VoxCPM2 voice design on Apple silicon. No reference audio or transcript prefix."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download
import mlx.core as mx
import numpy as np

from .auditions import ROOT, VOX, checked
from .mlx_batch import BatchModel, DTYPE, silu
from .preprocess import require

BATCH = 24
LIMIT = 64


def batches(jobs):
    ordered = sorted(jobs, key=lambda j: (j["language"], j["take"], j["clip"]))
    for i in range(0, len(ordered), BATCH):
        yield ordered[i:i+BATCH]


class DesignModel(BatchModel):
    def prefill(self, run):
        # Suppress the M1 reference prefill. Each row gets its own text below.
        pass

    def design(self, jobs):
        import torch

        ids = [self.tokens[j["prompt"]] + [101] for j in jobs]
        n = max(map(len, ids))
        left = mx.array([n - len(row) for row in ids])
        padded = mx.array([[0] * (n - len(row)) + row for row in ids])
        x = self.w["base_lm.embed_tokens.weight"][padded]
        pos = mx.arange(n)
        valid = pos[None, :] >= left[:, None]
        mask = ((pos[:, None] >= pos) & valid[:, None, :]) | (pos[:, None] == pos)
        h, bc = self.transformer(x, "base_lm", 28, mask[:, None])
        r, rc = self.transformer(self.fuse(h, mx.zeros_like(h)), "residual_lm", 8, mask[:, None])
        h, r = h[:, -1:], r[:, -1:]
        active = np.arange(len(jobs))
        previous = mx.zeros((len(active), 4, 64), dtype=DTYPE)
        rows = []
        for job in jobs:
            gen = torch.Generator().manual_seed(job["seed"])
            rows.append(torch.stack([torch.randn(64, 4, generator=gen, dtype=torch.bfloat16)
                                     for _ in range(LIMIT)]).transpose(1, 2).float().numpy())
        noise = mx.array(np.stack(rows)).astype(DTYPE)
        outputs = [[] for _ in jobs]
        for step in range(LIMIT):
            logits = self.linear(silu(self.linear(h, "stop_proj")), "stop_head")
            patch = self.sample(h, r, previous, noise[mx.array(active), step])
            mx.eval(patch, logits)
            values = np.asarray(patch.astype(mx.float32))
            require(np.isfinite(values).all(), "invalid latent patch")
            for j, ix in enumerate(active):
                outputs[ix].append(values[j])
            stop = np.asarray(mx.argmax(logits[:, 0], axis=1)) == 1
            keep = np.flatnonzero(~stop if step > 2 else np.ones_like(stop))
            if not len(keep) or step + 1 == LIMIT:
                break
            if len(keep) < len(active):
                idx = mx.array(keep)
                active = active[keep]
                patch = patch[idx]
                bc, rc = ([(k[idx], v[idx]) for k, v in cache] for cache in (bc, rc))
            previous = patch
            z = self.acoustic(patch)
            mask = mx.arange(n + 1) >= left[mx.array(active)][:, None, None, None]
            h, bc = self.transformer(z, "base_lm", 28, mask, bc, n)
            h = self.quantize(h)
            r, rc = self.transformer(self.fuse(h, z), "residual_lm", 8, mask, rc, n)
            n += 1
        return {job["clip"]: np.stack(patches) for job, patches in zip(jobs, outputs, strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root
    render_jobs(root, checked(root))


def render_jobs(root, jobs):
    folder = Path(snapshot_download(VOX["model"], revision=VOX["revision"], local_files_only=True))
    mx.set_cache_limit(700 * 1024**2)
    model = DesignModel(folder, root)
    for i, batch in enumerate(batches(jobs)):
        target = root / f"batch{i}.npz"
        require(not target.exists(), "batch already exists")
        data = model.design(batch)
        temp = target.with_suffix(".tmp.npz")
        np.savez(temp, **data)
        temp.replace(target)
        print(i, batch[0]["language"], [len(x) for x in data.values()], flush=True)


if __name__ == "__main__":
    main()
