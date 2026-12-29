"""Batched reference-mode inference for the pinned VoxCPM2 model on Apple Silicon."""
import argparse
from itertools import groupby
from pathlib import Path
import time

import mlx.core as mx
import numpy as np

from .robustness import DESIGN, RUN, SPEC, VOICES, jobs, read_json

DTYPE = mx.float16
DIT = "feat_decoder.estimator."
ENC = "feat_encoder."


def silu(x):
    return x * mx.sigmoid(x)


class BatchModel:
    """One padded reference per row. The text and seed axes are expanded separately."""
    def __init__(self, folder, run):
        config = read_json(folder / "config.json")
        self.w = {k: v.astype(DTYPE) for k, v in mx.load(str(folder / "model.safetensors")).items()}
        mx.eval(self.w)
        factors = mx.array(config["lm_config"]["rope_scaling"]["short_factor"])
        self.freq = factors * (10000 ** (mx.arange(64) / 64))
        self.times = mx.array(np.load(run / "time.npy")).astype(DTYPE)
        self.steps = np.load(run / "delta.npy").tolist()
        self.noise = mx.array(np.stack([np.load(run / f"seed{s}.npy")
                                        for s in read_json(SPEC)["seeds"]])).astype(DTYPE)
        self.tokens = read_json(run / "tokens.json")
        self.prefill(run)

    def linear(self, x, name):
        y = x @ self.w[name + ".weight"].T
        b = self.w.get(name + ".bias")
        return y if b is None else y + b

    def norm(self, x, name):
        return mx.fast.rms_norm(x, self.w[name + ".weight"], 1e-5)

    def transformer(self, x, name, count, mask=None, history=None, offset=0):
        b, n, _ = x.shape
        store = []
        for i in range(count):
            layer = f"{name}.layers.{i}."
            h = self.norm(x, layer + "input_layernorm")
            def project(kind):
                y = self.linear(h, layer + "self_attn." + kind + "_proj")
                y = y.reshape(b, n, -1, 128).transpose(0, 2, 1, 3)
                if kind != "v" and name != "residual_lm":
                    y = mx.fast.rope(y, 128, traditional=False, base=None, scale=1.,
                                     offset=offset, freqs=self.freq)
                return y
            q, k, v = (project(kind) for kind in "qkv")
            if history is not None:
                k = mx.concatenate([history[i][0], k], axis=2)
                v = mx.concatenate([history[i][1], v], axis=2)
            if mask is not None:
                store.append((k, v))
            z = mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5, mask=mask)
            x = x + self.linear(z.transpose(0, 2, 1, 3).reshape(b, n, -1), layer + "self_attn.o_proj")
            h = self.norm(x, layer + "post_attention_layernorm")
            gated = silu(self.linear(h, layer + "mlp.gate_proj")) * self.linear(h, layer + "mlp.up_proj")
            x = x + self.linear(gated, layer + "mlp.down_proj")
        return self.norm(x, name + ".norm"), store

    def quantize(self, x):
        levels = mx.round(9 * mx.tanh(self.linear(x, "fsq_layer.in_proj"))) / 9
        return self.linear(levels, "fsq_layer.out_proj")

    def acoustic(self, patches):
        proj = self.linear(patches, ENC + "in_proj")
        cls = mx.broadcast_to(self.w[ENC + "special_token"].reshape(1, 1, -1), (len(patches), 1, 1024))
        h, _ = self.transformer(mx.concatenate([cls, proj], 1), ENC + "encoder", 12)
        return self.linear(h[:, :1], "enc_to_lm_proj")

    def fuse(self, h, z):
        return self.linear(mx.concatenate([h, z], -1), "fusion_concat_proj")

    def prefill(self, run):
        refs = [np.load(run / (v + ".npy")) for v in VOICES]
        width = max(map(len, refs))
        self.left = mx.array([width - len(r) for r in refs])
        patches = mx.array(np.concatenate(refs)).astype(DTYPE)
        features = self.acoustic(patches)[:, 0]
        table = self.w["base_lm.embed_tokens.weight"]
        rows, start = [], 0
        for ref in refs:
            end = start + len(ref)
            row = mx.concatenate([table[103:104], features[start:end], table[104:105]])
            rows.append(mx.pad(row, [(width - len(ref), 0), (0, 0)]))
            start = end
        z = mx.stack(rows)
        self.prefix = width + 2
        pos = mx.arange(self.prefix)
        valid = pos[None, :] >= self.left[:, None]
        # Padding queries only attend to themselves. Valid queries never see padding.
        mask = ((pos[:, None] >= pos) & valid[:, None, :]) | (pos[:, None] == pos)
        h, self.base_cache = self.transformer(z, "base_lm", 28, mask[:, None])
        audio = (pos[None, :] > self.left[:, None]) & (pos < self.prefix - 1)
        h = mx.where(audio[..., None], self.quantize(h), h)
        residual = self.fuse(h, z * audio[..., None])
        _, self.res_cache = self.transformer(residual, "residual_lm", 8, mask[:, None])
        mx.eval(self.base_cache, self.res_cache)

    def sample(self, h, r, previous, noise):
        mu = mx.concatenate([self.linear(h, "lm_to_dit_proj"), self.linear(r, "res_to_dit_proj")], 1)
        mu = mx.concatenate([mu, mx.zeros_like(mu)])
        cond = self.linear(previous, DIT + "cond_proj")
        cond = mx.concatenate([cond, cond])
        x = noise
        # Upstream zero-star guidance skips the first velocity update.
        for i in range(1, 10):
            xt = self.linear(x, DIT + "in_proj")
            time_token = mx.broadcast_to(self.times[i], (len(mu), 1, 1024))
            seq = mx.concatenate([mu, time_token, cond, mx.concatenate([xt, xt])], 1)
            y, _ = self.transformer(seq, DIT + "decoder", 12)
            pred = self.linear(y[:, -4:], DIT + "out_proj").astype(mx.float32)
            pos, neg = mx.split(pred, 2)
            dot = (pos * neg).sum((1, 2), keepdims=True)
            scale = dot / ((neg * neg).sum((1, 2), keepdims=True) + 1e-8)
            x = (x - self.steps[i] * (2 * pos - scale * neg)).astype(DTYPE)
        return x

    def generate(self, text):
        ids = self.tokens[text] + [101]
        x = mx.broadcast_to(self.w["base_lm.embed_tokens.weight"][mx.array(ids)],
                            (len(VOICES), len(ids), 2048))
        n = self.prefix + len(ids)
        pos = mx.arange(n)
        mask = (pos >= self.left[:, None, None, None]) & (pos[-len(ids):, None] >= pos)
        h, bc = self.transformer(x, "base_lm", 28, mask, self.base_cache, self.prefix)
        r, rc = self.transformer(self.fuse(h, mx.zeros_like(h)), "residual_lm", 8,
                                 mask, self.res_cache, self.prefix)
        def expand(cache):
            return [(mx.repeat(k, 3, 0), mx.repeat(v, 3, 0)) for k, v in cache]
        bc, rc = expand(bc), expand(rc)
        h, r = mx.repeat(h[:, -1:], 3, 0), mx.repeat(r[:, -1:], 3, 0)
        active = np.arange(len(VOICES) * 3)
        previous = mx.zeros((len(active), 4, 64), dtype=DTYPE)
        output = [[] for _ in active]
        limit = min(64, (len(ids) - 1) * 6 + 10)
        for t in range(limit):
            logits = self.linear(silu(self.linear(h, "stop_proj")), "stop_head")
            patch = self.sample(h, r, previous, self.noise[mx.array(active % 3), t])
            mx.eval(patch, logits)
            values = np.asarray(patch.astype(mx.float32))
            if not np.isfinite(values).all():
                raise ValueError("Non-finite patch")
            stop = np.asarray(mx.argmax(logits[:, 0], axis=1)) == 1
            for j, ix in enumerate(active):
                output[ix].append(values[j])
            keep = np.flatnonzero(~stop if t > 2 else np.ones_like(stop))
            if not len(keep) or t + 1 == limit:
                break
            if len(keep) < len(active):
                idx = mx.array(keep)
                active = active[keep]
                patch = patch[idx]
                bc, rc = ([(k[idx], v[idx]) for k, v in cache] for cache in (bc, rc))
            previous = patch
            z = self.acoustic(patch)
            mask = mx.arange(n + 1) >= self.left[mx.array(active // 3)][:, None, None, None]
            h, bc = self.transformer(z, "base_lm", 28, mask, bc, n)
            h = self.quantize(h)
            r, rc = self.transformer(self.fuse(h, z), "residual_lm", 8, mask, rc, n)
            n += 1
        return [np.stack(x) for x in output], limit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download
    cfg = read_json(DESIGN)
    folder = Path(snapshot_download(cfg["model"], revision=cfg["revision"], local_files_only=True))
    run = args.run
    spec = read_json(SPEC)
    if spec != read_json(run / "scripts.json"):
        raise ValueError("Run scripts changed")
    mx.set_cache_limit(700 * 1024**2)
    start = time.monotonic()
    model = BatchModel(folder, run)
    print("Ready", time.monotonic() - start, flush=True)
    for text, group in groupby(jobs(spec), key=lambda row: row["text"]):
        batch = list(group)
        tag = batch[0]["line"] + "_" + batch[0]["target"]
        if args.test and tag != "keys_en":
            continue
        target = run / (("test_" if args.test else "") + tag + ".npz")
        if target.exists():
            continue
        start = time.monotonic()
        outputs, limit = model.generate(text)
        data = {job["clip"]: arr for job, arr in zip(batch, outputs, strict=True)}
        temp = target.with_suffix(".tmp.npz")
        np.savez(temp, limit=limit, **data)
        temp.replace(target)
        print(tag, round(time.monotonic()-start, 2), [len(x) for x in outputs], flush=True)


if __name__ == "__main__":
    main()
