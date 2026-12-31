"""M2.5 and M2.7–M2.9 private voice-design auditions from a reviewed M2.4 description report."""

import argparse
from collections import Counter
from datetime import date, datetime, timezone
from itertools import combinations, product
from pathlib import Path

import numpy as np

from .benchmark import read_json, save_json
from .descriptions import BANK, LANGUAGES, REGISTERS, SCHEMA, VOX, prompts
from .features import document
from .pilot import digest
from .preprocess import identifier, require
from .robustness_results import distance, units

ATTEMPTS = 3
PAIR_LIMIT = 0.75
ROOT = Path("runs/m2.5")
CUES = {"F": "An adult woman. ", "M": "An adult man. ", "open": ""}


def with_presentation(prompt, target):
    """Apply a creator-selected presentation to the design, leaving the script intact."""
    require(isinstance(target, str) and target in CUES, "invalid presentation target")
    require(prompt.startswith("(") and ")" in prompt, "expected a design prompt")
    return "(" + CUES[target] + prompt[1:]


def plan(report, review):
    data, fingerprint = document(report)
    grants, grant_sha = document(review)
    bank, bank_sha = document(BANK)
    require(data["schema"] == SCHEMA and data["scope"] == "descriptions_only"
            and data["split"] == "development" and data["review_sha256"]
            and data["voxcpm2"] == VOX and data["bank_sha256"] == bank_sha
            and data["lines"] == bank["lines"], "expected reviewed M2.4 development prompts")
    require(grants["descriptions_sha256"] == fingerprint, "review does not cover this report")
    library = {d["id"]: d for d in bank["directions"]}
    today = datetime.now(timezone.utc).date()
    cases = sorted(data["cases"], key=lambda c: c["character_id"])
    ids = [identifier(c["character_id"]) for c in cases]
    require(len(set(ids)) == len(ids) == 24 and set(ids) == set(grants["characters"]),
            "expected 24 unique reviewed characters")
    guided = "presentation" in grants
    targets = grants.get("presentation", {})
    if guided:
        require(isinstance(targets, dict) and set(targets) == set(ids),
                "each character needs an explicit presentation target or open")
    feedback = grants.get("casting")
    if "casting" in grants:
        require(guided and isinstance(feedback, dict) and set(feedback) == set(ids)
                and grants.get("scope") == "private_local_feedback_auditions"
                and grants.get("reviewer") and grants.get("evidence"), "invalid casting review")
    adaptive = grants.get("adaptive")
    if "adaptive" in grants:
        from .adaptive import SCOPE
        require(guided and feedback is None and isinstance(adaptive, dict) and set(adaptive) == set(ids)
                and grants.get("scope") == SCOPE and grants.get("reviewer") and grants.get("evidence"),
                "invalid adaptive review")
    jobs, cells = [], Counter()
    for i, case in enumerate(cases):
        cid = case["character_id"]
        grant = grants["characters"][cid]
        require(case["condition"] == "portrait" and case["roles"] == ["original"],
                "pilot requires the portrait-only condition")
        require(grant["voice_audition"] == "approved" and grant["h3_derived"] is False
                and identifier(grant["rights_id"]) and date.fromisoformat(grant["valid_through"]) >= today,
                f"missing or expired private audition approval for {cid}")
        lang = grant["language"]
        require(lang in LANGUAGES and grant["domain"] in ("anime", "realistic"), "invalid slot")
        cells[lang, grant["domain"]] += 1
        choices = case["choices"]
        require(len(choices) == 3 and {d["register"] for d in choices} == set(REGISTERS),
                "expected three distinct pitch registers")
        if feedback is not None:
            require(set(feedback[cid]) == {d["id"] for d in choices}, "missing reviewed direction")
        if adaptive is not None:
            require(set(adaptive[cid]) == {d["id"] for d in choices}, "missing adaptive slot")
        for slot, choice in enumerate(choices):
            direction = library[choice["id"]]
            require(all(choice[k] == v for k, v in direction.items())
                    and choice["prompts"] == prompts(direction["voice"], data["lines"]),
                    "changed voice prompt")
            prompt = with_presentation(choice["prompts"][lang], targets.get(cid, "open"))
            if feedback is not None:
                from .casting import design
                text = design(direction, targets[cid], feedback[cid][direction["id"]])
                prompt = prompts(text, data["lines"])[lang]
            if adaptive is not None:
                from .adaptive import design
                text = design(targets[cid], adaptive[cid][direction["id"]], lang)
                prompt = prompts(text, data["lines"])[lang]
            for take in range(ATTEMPTS):
                seed = 250000 + i * 100 + slot * 10 + take
                jobs.append(dict(clip=f"{cid}_{slot+1}_{take+1}", character=cid, domain=grant["domain"],
                                 language=lang, direction=direction["id"], rank=slot+1, take=take+1,
                                 seed=seed, prompt=prompt, line=data["lines"][lang]))
    require(len(cells) == 6 and set(cells.values()) == {4}, "unbalanced language slots")
    schema = "kao2koe.m2.7.jobs.v1" if guided else "kao2koe.m2.5.jobs.v1"
    if feedback is not None:
        schema = "kao2koe.m2.8.jobs.v1"
    if adaptive is not None:
        schema = "kao2koe.m2.9.jobs.v1"
    return dict(schema=schema, descriptions_sha256=fingerprint,
                review_sha256=grant_sha, model=VOX, jobs=jobs)


def checked(root):
    current = plan(root / "descriptions.json", root / "audition-review.json")
    require(current == read_json(root / "jobs.json"), "audition plan changed")
    return current["jobs"]


def prepare(root):
    spec = plan(root / "descriptions.json", root / "audition-review.json")
    prepare_jobs(root, spec)


def prepare_jobs(root, spec):
    from .robustness import sampling, SPEC
    from .voxcpm2 import Renderer

    require(not (root / "jobs.json").exists(), "use a fresh run folder")
    model = Renderer(VOX, "cpu", True).model
    require(model.audio_start_token == 101 and not model.config.lm_config.use_mup,
            "unexpected VoxCPM2 configuration")
    tokens = {job["prompt"]: model.text_tokenizer(job["prompt"]) for job in spec["jobs"]}
    save_json(root / "tokens.json", tokens)
    sampling(model, read_json(SPEC), root)
    save_json(root / "jobs.json", spec)
    print(len(tokens), "unique targets,", len(spec["jobs"]), "takes")


def decode(root, wait=False):
    decode_jobs(root, checked(root), wait)


def decode_jobs(root, jobs, wait=False):
    import soundfile as sf
    from .pilot import measure
    from .robustness import load_codec, waveform, wait_for

    folder = root / "audio"
    folder.mkdir(exist_ok=True)
    codec = load_codec()
    pending = {j["clip"] for j in jobs}
    for i in range((len(jobs) + 23) // 24):
        path = root / f"batch{i}.npz"
        wait_for(path, wait)
        with np.load(path, allow_pickle=False) as batch:
            require(len(batch.files) == min(24, len(pending)) and set(batch.files) <= pending, "unexpected batch")
            for clip in batch.files:
                pending.remove(clip)
                patches = batch[clip]
                wav = folder / f"{clip}.wav"
                meta = wav.with_suffix(".json")
                if meta.exists():
                    saved = read_json(meta)
                    require(saved["sha256"] == digest(wav) and saved["patches"] == len(patches),
                            "audio changed")
                    continue
                x = waveform(codec, patches)
                stats = measure(x, 48000, record_quiet=True)
                gain = min(1.0, 0.98 / stats["peak"])
                sf.write(wav, x * gain, 48000, subtype="PCM_24")
                y, sr = sf.read(wav)
                record = dict(measure(y, sr, record_quiet=True), patches=len(patches), gain=gain,
                              sample_rate=sr, sha256=digest(wav), file=wav.name, at_cap=len(patches) == 64)
                tmp = meta.with_suffix(".tmp")
                save_json(tmp, record)
                tmp.replace(meta)
        print("Decoded", len(jobs)-len(pending), flush=True)
    require(not pending, "incomplete run")


def verified_wav(root, clip, wait=False):
    from .robustness import wait_for
    wav = root / "audio" / f"{clip}.wav"
    wait_for(wav.with_suffix(".json"), wait)
    stats = read_json(wav.with_suffix(".json"))
    require(stats["file"] == wav.name and digest(wav) == stats["sha256"], "changed audio")
    return wav, stats


def transcribe(root, size, path, wait=False):
    transcribe_jobs(root, checked(root), size, path, wait)


def transcribe_jobs(root, jobs, size, path, wait=False):
    from .speech_check import MEDIUM, SMALL, decoding, load_model, mx, read_mel

    jobs = sorted(jobs, key=lambda j: (j["language"], j["take"], j["clip"]))
    mx.set_cache_limit(550 * 1024**2)
    model = load_model(path, SMALL if size == "small" else MEDIUM)
    results = {}
    for i in range(0, len(jobs), 6):
        group = jobs[i:i+6]
        lang = group[0]["language"]
        require(all(job["language"] == lang for job in group), "mixed language group")
        files = [verified_wav(root, j["clip"], wait) for j in group]
        mel = mx.stack([read_mel(wav) for wav, _ in files]).astype(mx.float16)
        enc = model.encoder(mel)
        _, probs = decoding.detect_language(model, enc)
        outputs = decoding.decode(model, enc, language=lang, fp16=True, temperature=0,
                                  without_timestamps=True, sample_len=80)
        for job, (_, stats), prob, result in zip(group, files, probs, outputs, strict=True):
            results[job["clip"]] = dict(sha256=stats["sha256"], detected=max(prob, key=prob.get),
                                        transcript=result.text)
        print(size, len(results), flush=True)
    save_json(root / f"{size}.json", results)


def speakers(root, path, wait=False):
    speakers_jobs(root, checked(root), path, wait)


def speakers_jobs(root, jobs, path, wait=False):
    from scipy.signal import resample_poly
    import soundfile as sf
    from .encoders import load_ecapa

    jobs = sorted(jobs, key=lambda j: (j["language"], j["take"], j["clip"]))
    model = load_ecapa(path, offline=True)
    results = {}
    for job in jobs:
        clip = job["clip"]
        wav, stats = verified_wav(root, clip, wait)
        x, sr = sf.read(wav)
        require(sr == 48000 and x.ndim == 1, "expected mono 48 kHz")
        embedding = model(resample_poly(x, 1, 3).astype(np.float32))
        norm = np.linalg.norm(embedding)
        require(np.isfinite(norm) and norm > 0, "invalid embedding")
        results[clip] = dict(sha256=stats["sha256"], unit=(embedding / norm).tolist())
        if len(results) % 24 == 0:
            print("ECAPA", len(results), flush=True)
    save_json(root / "ecapa.json", results)


def edits(job, transcript):
    lang = job["language"]
    return distance(units(job["line"], lang, True), units(transcript, lang, True))


def pick(trials, vectors):
    """Choose one candidate per direction. Whisper small is never a selection input."""
    groups = [[r for r in trials if r["rank"] == rank] for rank in (1, 2, 3)]
    require(len(trials) == 9 and all(sorted(r["take"] for r in g) == [1, 2, 3] for g in groups),
            "incomplete take grid")
    require(len({r["character"] for r in trials}) == 1 and len({r["line"] for r in trials}) == 1,
            "inconsistent panel")
    def cosines(rows):
        return [float(np.dot(vectors[a["clip"]], vectors[b["clip"]])) for a, b in combinations(rows, 2)]

    def priority(rows):
        pairs = cosines(rows)
        return (sum(r["technical_flag"] for r in rows), sum(r["medium_edits"] for r in rows),
                sum(sim >= PAIR_LIMIT for sim in pairs), max(pairs), tuple(r["take"] for r in rows))

    chosen = min(product(*groups), key=priority)
    return [r["clip"] for r in chosen], cosines(chosen)


def technical_flag(stats, detected, language):
    # The pilot writes near_silent only when the condition is true.
    return (stats.get("near_silent", False) or stats["at_cap"]
            or not 1.2 <= stats["seconds"] <= 6.4 or detected != language)


def select(root):
    select_jobs(root, checked(root))


def select_jobs(root, jobs):
    medium, ecapa = (read_json(root / f"{name}.json") for name in ("medium", "ecapa"))
    trials, vectors, panels = [], {}, []
    for job in jobs:
        key = job["clip"]
        _, stats = verified_wav(root, key)
        trans, speaker = medium[key], ecapa[key]
        require(stats["sha256"] == trans["sha256"] == speaker["sha256"], "analysis mismatch")
        vec = np.asarray(speaker["unit"])
        require(vec.shape == (192,) and abs(np.linalg.norm(vec) - 1) < 1e-5, "bad speaker vector")
        vectors[key] = vec
        flag = technical_flag(stats, trans["detected"], job["language"])
        trials.append(dict(**job, **stats, technical_flag=flag, medium=trans["transcript"],
                           detected=trans["detected"], medium_edits=edits(job, trans["transcript"])))
    require(len({r["sha256"] for r in trials}) == len(trials), "duplicate waveform")
    for offset in range(0, len(trials), 9):
        group = trials[offset:offset+9]
        chosen, sims = pick(group, vectors)
        panels.append(dict(character=group[0]["character"], selected=chosen, cosines=sims))
    save_json(root / "selection.json", dict(plan_sha256=digest(root / "jobs.json"), trials=trials,
                                             panels=panels, pair_limit=PAIR_LIMIT))


def audit(root):
    audit_jobs(root, checked(root), 24)


def audit_jobs(root, jobs, characters):
    selected = read_json(root / "selection.json")
    require(selected["plan_sha256"] == digest(root / "jobs.json"), "changed selection inputs")
    small = read_json(root / "small.json")
    lookup = {}
    for job, row in zip(jobs, selected["trials"], strict=True):
        key = job["clip"]
        require(all(row[k] == v for k, v in job.items())
                and row["sha256"] == small[key]["sha256"] == verified_wav(root, key)[1]["sha256"],
                "audit mismatch")
        lookup[key] = dict(**row, small=small[key]["transcript"],
                           small_detected=small[key]["detected"], small_edits=edits(job, small[key]["transcript"]))
    chosen, summary = [], {}
    require(len(selected["panels"]) == characters, "missing panel")
    for panel in selected["panels"]:
        group = [lookup[k] for k in panel["selected"]]
        require([r["rank"] for r in group] == [1, 2, 3] and
                all(r["character"] == panel["character"] for r in group), "panel mismatch")
        chosen.extend(group)
    require(len({r["sha256"] for r in chosen}) == 3 * characters, "repeated take")
    for language in LANGUAGES:
        rows = [r for r in chosen if r["language"] == language]
        first = [r for r in lookup.values() if r["language"] == language and r["take"] == 1]
        summary[language] = dict(candidates=len(rows), technical_flags=sum(r["technical_flag"] for r in rows),
                                 seconds=round(sum(r["seconds"] for r in rows), 2))
        summary[language]["review_wording"] = sum(
            bool(r["medium_edits"] or r["small_edits"]) for r in rows)
        for size in ("medium", "small"):
            for label, pool in [("first", first), ("selected", rows)]:
                summary[language][f"{size}_{label}"] = sum(r[size+"_edits"] == 0 for r in pool)
    cos = [s for panel in selected["panels"] for s in panel["cosines"]]
    metrics = dict(raw_takes=len(lookup), candidates=len(chosen), languages=summary,
                   technical_flags_raw=sum(r["technical_flag"] for r in lookup.values()),
                   distinct_prompts=len({r["prompt"] for r in chosen}),
                   within_panel_pairs=len(cos), pairs_at_or_above_limit=sum(c >= PAIR_LIMIT for c in cos),
                   pair_limit=PAIR_LIMIT, max_cosine=round(max(cos), 6),
                   median_cosine=round(float(np.median(cos)), 6))
    save_json(root / "candidates.json", dict(summary=metrics, candidates=chosen, panels=selected["panels"]))
    save_json(root / "summary.json", metrics)
    print(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "decode", "ecapa", "medium", "small", "select", "audit"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.stage == "ecapa":
        speakers(args.root, args.checkpoint)
    elif args.stage in ("medium", "small"):
        if not args.checkpoint:
            parser.error("provide a Whisper checkpoint")
        transcribe(args.root, args.stage, args.checkpoint)
    else:
        {"prepare": prepare, "decode": decode, "select": select, "audit": audit}[args.stage](args.root)


if __name__ == "__main__":
    main()
