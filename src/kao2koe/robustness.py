"""Reference grids for M1.5, M1.6 paired alternatives and M1.7 held-out scripts."""
import json
from itertools import product
from pathlib import Path

from .benchmark import DESIGN, LANGUAGES, VOICES, collect, digest, read_json, save_json
from .encoders import BASELINE, read_table

SPEC = Path("experiments/m1_5_robustness/scripts.json")
ALTERNATIVES = Path("experiments/m1_6_pronunciation/scripts.json")
HOLDOUT = Path("experiments/m1_7_validation/scripts.json")
RUN = Path("runs/m1.5")


def jobs(spec, count=5):
    lines, seeds = spec["lines"], spec["seeds"]
    if (len(lines) != count or len({line["id"] for line in lines}) != count
            or len(seeds) != 3 or len(set(seeds)) != 3
            or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)):
        raise ValueError("Expected the specified line count and three unique seeds")
    for lang in LANGUAGES:
        if len({line[lang].strip() for line in lines if line[lang].strip()}) != count:
            raise ValueError("Need distinct nonempty sentences per language")
    for line, lang, voice, seed in product(lines, LANGUAGES, VOICES, seeds):
        if not line["id"].isascii() or not line["id"].isalpha():
            raise ValueError("Use alphabetic sentence identifiers")
        name = f"{voice}_{lang}_{line['id']}_{seed}"
        yield dict(clip=name, voice=voice, source=voice[:2], target=lang,
                   line=line["id"], seed=seed, text=line[lang])


def variant_jobs(spec):
    """M1.6 pairs each alternate input with the original spoken target."""
    original = read_json(SPEC)
    lines = {r["id"]: r for r in original["lines"]}
    expected = {("th", "keys"), ("ja", "train"),
                ("th", "time"), ("ja", "time"), ("th", "shop"), ("ja", "shop")}
    pairs = [(r["target"], r["line"]) for r in spec["variants"]]
    if len(pairs) != len(expected) or set(pairs) != expected or spec["seeds"] != original["seeds"]:
        raise ValueError("Unexpected M1.6 design")
    texts = set()
    for item in spec["variants"]:
        lang, base = item["target"], item["line"]
        target = lines[base][lang]
        for variant in ("a", "b"):
            text = item[variant]
            if not text.strip() or text in texts or text == target:
                raise ValueError("Missing or repeated alternative")
            texts.add(text)
            line = base + "_" + variant
            for voice, seed in product(VOICES, spec["seeds"]):
                yield dict(clip=f"{voice}_{lang}_{line}_{seed}", voice=voice,
                           source=voice[:2], target=lang, line=line, seed=seed,
                           text=text, canonical=target, variant=variant, base=base)


def references(folder):
    for filename in ("design.json", "clips.csv"):
        if digest(DESIGN.with_name(filename)) != BASELINE[filename]:
            raise ValueError("M1.3 manifest changed")
    config = read_json(DESIGN)
    if read_json(folder / "design.json") != config:
        raise ValueError("M1.3 configuration changed")
    clips, rows = collect(folder, config, references_only=True)
    original = {r["clip"]: r["sha256"] for r in read_table(DESIGN.with_name("clips.csv"))}
    for voice in VOICES:
        if rows[voice]["sha256"] != original[voice]:
            raise ValueError(f"Wrong reference for {voice}")
    return clips


def prepare(folder, run, alternatives=False, holdout=False):
    import torch
    import numpy as np
    from .voxcpm2 import Renderer

    references(folder)
    spec = read_json(HOLDOUT if holdout else ALTERNATIVES if alternatives else SPEC)
    grid = list(variant_jobs(spec) if alternatives else jobs(spec, 10 if holdout else 5))
    run.mkdir(exist_ok=True, parents=True)
    save_json(run / "scripts.json", spec)
    model = Renderer(read_json(DESIGN), "cpu", True).model
    sampling(model, spec, run)
    tokens = {j["text"]: model.text_tokenizer(j["text"]) for j in grid}
    save_json(run / "tokens.json", tokens)
    with torch.inference_mode():
        for voice in VOICES:
            x = model._encode_wav(str(folder / voice / "reference.wav"))
            np.save(run / (voice + ".npy"), x.float().numpy())
            print(voice, x.shape, flush=True)

def sampling(model, spec, run):
    """The same three independent CPU noise streams are replayed for each condition."""
    import torch
    import numpy as np
    for seed in spec["seeds"]:
        gen = torch.Generator().manual_seed(seed)
        noise = torch.stack([torch.randn((64, 4), dtype=torch.bfloat16, generator=gen)
                             for _ in range(64)])
        np.save(run / f"seed{seed}.npy", noise.transpose(1, 2).float().numpy())
    with torch.inference_mode():
        t = torch.linspace(1, 0, 11, dtype=torch.bfloat16)
        t = t + (torch.cos(torch.pi / 2 * t) - 1 + t)
        dit = model.feat_decoder.estimator
        emb = dit.time_mlp(dit.time_embeddings(t[:-1]))
        emb += dit.delta_time_mlp(dit.time_embeddings(torch.zeros_like(t[:-1])))
        np.save(run / "time.npy", emb.float().numpy())
        np.save(run / "delta.npy", (t[:-1] - t[1:]).float().numpy())


def load_codec():
    from huggingface_hub import snapshot_download
    import torch
    from voxcpm.modules.audiovae import AudioVAEV2, AudioVAEConfigV2
    cfg = read_json(DESIGN)
    folder = Path(snapshot_download(cfg["model"], revision=cfg["revision"], local_files_only=True))
    params = read_json(folder / "config.json")["audio_vae_config"]
    codec = AudioVAEV2(config=AudioVAEConfigV2(**params))
    weights = torch.load(folder / "audiovae.pth", map_location="cpu", weights_only=True)
    codec.load_state_dict(weights.get("state_dict", weights), strict=True)
    return codec.float().eval()


def waveform(codec, patches):
    import torch
    with torch.inference_mode():
        z = torch.from_numpy(patches).reshape(-1, 64).T.contiguous().unsqueeze(0)
        return codec.decode(z)[0, 0].numpy()


def wait_for(path, wait):
    import time
    for _ in range(900 if wait else 0):
        if path.exists():
            return
        time.sleep(1)
    if not path.exists():
        raise FileNotFoundError(path)


def checked_run(run):
    spec = read_json(run / "scripts.json")
    if len(spec.get("lines", [])) == 10 and spec == read_json(HOLDOUT):
        return list(jobs(spec, 10))
    if "variants" in spec and spec == read_json(ALTERNATIVES):
        return list(variant_jobs(spec))
    if spec != read_json(SPEC):
        raise ValueError("Run scripts changed")
    return list(jobs(spec))


def decode(folder, run, wait):
    import numpy as np
    import soundfile as sf
    from .pilot import measure
    from .similarity import checked_audio
    from itertools import groupby

    references(folder)
    grid = checked_run(run)
    # M1.7 keeps nonzero near-silent failures for analysis without changing gain.
    record_quiet = read_json(run / "scripts.json") == read_json(HOLDOUT)
    codec = load_codec()
    audio = run / "audio"
    audio.mkdir(exist_ok=True)
    for text, group in groupby(grid, key=lambda r: r["text"]):
        rows = list(group)
        tag = rows[0]["line"] + "_" + rows[0]["target"]
        path = run / (tag + ".npz")
        wait_for(path, wait)
        with np.load(path) as pack:
            if set(pack.files) != {"limit", *(j["clip"] for j in rows)}:
                raise ValueError(f"Unexpected batch: {tag}")
            for row in rows:
                name = row["clip"]
                wav = audio / (name + ".wav")
                meta = wav.with_suffix(".json")
                reference = folder / row["voice"] / "reference.wav"
                row["reference_sha256"] = digest(reference)
                if meta.exists():
                    old = read_json(meta)
                    if any(old[k] != v for k, v in row.items()):
                        raise ValueError(f"{name}: settings changed")
                    checked_audio(wav, old, record_quiet=record_quiet)
                    continue
                patches = pack[name]
                x = waveform(codec, patches)
                stats = measure(x, 48000, record_quiet=record_quiet)
                gain = min(1.0, 0.98 / stats["peak"])
                sf.write(wav, x * gain, 48000, subtype="PCM_24")
                y, sr = sf.read(wav)
                info = dict(**row, **measure(y, sr, record_quiet=record_quiet), sample_rate=sr, file=wav.name,
                            gain=gain, sha256=digest(wav), at_cap=len(patches) == int(pack["limit"]))
                tmp = meta.with_suffix(".tmp")
                tmp.write_text(json.dumps(info, ensure_ascii=False) + "\n", encoding="utf-8")
                tmp.replace(meta)
                print(name, info["seconds"], info["at_cap"], flush=True)


def listening_sample(spec):
    """Select one clip per script and direction, independently of any scores."""
    for i, line in enumerate(spec["lines"]):
        for t, target in enumerate(LANGUAGES):
            for s, source in enumerate(LANGUAGES):
                voice = source + str((i + t + s) % 4 + 1)
                seed = spec["seeds"][(i + t + s) % 3]
                yield f"{voice}_{target}_{line['id']}_{seed}"


def verified(run, row):
    from .similarity import checked_audio
    path = run / "audio" / (row["clip"] + ".wav")
    info = read_json(path.with_suffix(".json"))
    if any(info[k] != v for k, v in row.items()):
        raise ValueError(f"Unexpected settings at {path}")
    quiet = info.get("near_silent", False) and read_json(run / "scripts.json") == read_json(HOLDOUT)
    return checked_audio(path, info, record_quiet=quiet), info


def score(run, folder, label, checkpoint, offline):
    import numpy as np
    from scipy.signal import resample_poly
    from .encoders import load_ecapa
    from .similarity import load_encoder
    from .benchmark import write_table

    refs = references(folder)
    grid = checked_run(run)
    encoder = load_ecapa(checkpoint, offline) if label == "ecapa" else load_encoder(checkpoint, offline)

    def embed(x):
        vector = encoder(resample_poly(x, 1, 3).astype(np.float32)).astype(np.float64)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm < 1e-12:
            raise ValueError("Invalid speaker embedding")
        return vector / norm

    bank = np.stack([embed(refs[v]) for v in VOICES])
    ref_hashes = {v: digest(folder / v / "reference.wav") for v in VOICES}
    rows = []
    for j in grid:
        audio, info = verified(run, j)
        if info["reference_sha256"] != ref_hashes[j["voice"]]:
            raise ValueError("Wrong reference for " + j["clip"])
        scores = bank @ embed(audio)
        rows.append(dict(clip=j["clip"], sha256=info["sha256"], **dict(zip(VOICES, scores.tolist()))))
        if len(rows) % 36 == 0:
            print(label, len(rows), flush=True)
    write_table(run / (label + ".csv"), rows)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "decode", "wavlm", "ecapa"])
    parser.add_argument("--baseline", type=Path, default=Path("runs/m1.3"))
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--offline", action="store_true")
    design = parser.add_mutually_exclusive_group()
    design.add_argument("--holdout", action="store_true", help="Prepare M1.7 inputs")
    design.add_argument("--alternatives", action="store_true", help="Prepare M1.6 inputs")
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if (args.alternatives or args.holdout) and (args.phase != "prepare" or args.run == RUN):
        parser.error("Specify prepare with a new --run directory")
    if args.phase == "prepare":
        prepare(args.baseline, args.run, args.alternatives, args.holdout)
    elif args.phase == "decode":
        decode(args.baseline, args.run, args.wait)
    else:
        score(args.run, args.baseline, args.phase, args.checkpoint, args.offline)


if __name__ == "__main__":
    main()
