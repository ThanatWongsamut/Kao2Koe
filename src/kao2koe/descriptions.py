"""Rank written voice directions with frozen SigLIP 2 and format VoxCPM2 prompts."""

import argparse
from datetime import date, datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from . import features, siglip
from .preprocess import require

SCHEMA = "kao2koe.m2.4.descriptions.v1"
BANK = Path("experiments/m2_4_descriptions/bank.json")
LANGUAGES = {"th": "Thai", "en": "English", "ja": "Japanese"}
REGISTERS = ("low", "middle", "high")
VOX = dict(model="openbmb/VoxCPM2", revision="32279effe8c19989596f05d353d1447f51d9e915",
           cfg_value=2.0, inference_timesteps=10)


def validate_bank(bank):
    directions = bank["directions"]
    require(set(bank["lines"]) == set(LANGUAGES), "expected Thai, English and Japanese scripts")
    require(len({d["id"] for d in directions}) == len({d["voice"] for d in directions})
            == len(directions), "repeated voice direction")
    require({d["register"] for d in directions} == set(REGISTERS), "missing or invalid register")
    texts = list(bank["lines"].values())
    for direction in directions:
        cues = direction["visual"]
        require(isinstance(cues, list) and len(cues) == 2, "expected two cues per direction")
        texts.extend([direction["voice"], *cues])
    require(all(isinstance(s, str) and s.strip() and s.isprintable()
                and not any(c in s for c in "()（）") for s in texts), "invalid prompt text")


def unit_matrix(array, rows):
    require(array.dtype == np.float32 and array.shape == (rows, siglip.WIDTH)
            and np.isfinite(array).all()
            and np.allclose(np.linalg.norm(array, axis=1), 1, rtol=0, atol=1e-5),
            "expected finite unit vectors with the pinned width")
    return array.astype(np.float64)


def read_bank(bank_path, phrases):
    bank, digest = features.document(bank_path)
    validate_bank(bank)
    data = phrases.read_bytes()
    with np.load(BytesIO(data), allow_pickle=False) as cache:
        require(cache["revision"].item() == siglip.REVISION
                and cache["bank_sha256"].item() == digest, "stale phrase cache")
        n = len(bank["directions"])
        cues = unit_matrix(cache["vectors"], n * 2).reshape(n, 2, siglip.WIDTH)
    return bank, cues, digest, sha256(data).hexdigest()


def check_review(plan, digest, review_path):
    if plan["split"] == "fixture":
        require(review_path is None, "fixture runs cannot use development approvals")
        return None
    require(review_path is not None, "separate description review required")
    review, review_sha = features.document(review_path)
    require(review["features_sha256"] == digest, "review does not cover this feature cache")
    today = datetime.now(timezone.utc).date()
    for aid in {row["asset_id"] for row in plan["rows"]}:
        grant = review["assets"].get(aid)
        require(grant and grant["voice_description"] == "approved"
                and grant["h3_derived"] is False
                and date.fromisoformat(grant["valid_through"]) >= today,
                f"no active description grant for {aid}")
    return review_sha


def read_features(inputs, views, cache, rights, review):
    meta, digest = features.document(cache / "manifest.json")
    encoder = meta["encoder"]
    require(encoder["model"] == siglip.MODEL and encoder["revision"] == siglip.REVISION
            and encoder["files"] == siglip.FILES and encoder["pooling"] == "pooler_output"
            and encoder["width"] == siglip.WIDTH, "unexpected visual encoder")
    # Rebuild the exact selection and lineage instead of accepting arbitrary row indices.
    plan = features.plan(inputs, views, meta["condition"], rights)
    require(all(meta[k] == v for k, v in plan.items()), "feature selection or provenance changed")
    review_sha = check_review(plan, digest, review)
    unit = meta["arrays"]["unit"]
    path = cache / "unit.npy"
    require(unit["path"] == path.name and not path.is_symlink(), "invalid feature path")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == unit["sha256"], "changed feature matrix")
    images = unit_matrix(np.load(BytesIO(data), allow_pickle=False), len(plan["rows"]))
    return plan, images, digest, review_sha


def prompts(voice, lines):
    return {language: f"({voice} Speaking natural {name}. Clean studio recording.){lines[language]}"
            for language, name in LANGUAGES.items()}


def rank(images, cues, bank):
    # Every selected view has equal weight. Keep the two cue scores for inspection.
    scores = (cues @ images.T).mean(axis=2)
    directions = bank["directions"]
    means = scores.mean(axis=1)
    order = sorted(range(len(directions)), key=lambda i: (-means[i], directions[i]["id"]))
    used, choices = set(), []
    for i in order:
        direction = directions[i]
        if direction["register"] in used:
            continue
        used.add(direction["register"])
        choices.append({**direction, "mean_cosine": float(means[i]),
                        "cue_cosines": scores[i].tolist(),
                        "prompts": prompts(direction["voice"], bank["lines"])})
    return choices, {directions[i]["id"]: float(means[i]) for i in order}


def run(inputs, views, cache, phrases, out, *, bank=BANK, rights=None, review=None):
    require(not out.exists(), "choose a new output path")
    plan, vectors, digest, review_sha = read_features(inputs, views, cache, rights, review)
    library, cues, bank_sha, phrase_sha = read_bank(bank, phrases)
    cases = []
    for row in plan["characters"]:
        for mode, indices in row["selections"].items():
            choices, scores = rank(vectors[indices], cues, library)
            cases.append(dict(character_id=row["character_id"], family_id=row["family_id"],
                              condition=mode, rows=indices,
                              roles=[plan["rows"][i]["role"] for i in indices],
                              choices=choices, scores=scores))
    result = dict(schema=SCHEMA, split=plan["split"], scope="descriptions_only",
                  features_sha256=digest, review_sha256=review_sha, bank_sha256=bank_sha,
                  phrases_sha256=phrase_sha, siglip_revision=siglip.REVISION,
                  voxcpm2=VOX, lines=library["lines"], cases=cases)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "views", "cache", "phrases", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--rights", type=Path, help="original M2.3 feature grants")
    parser.add_argument("--review", type=Path, help="current private description grants")
    args = parser.parse_args()
    try:
        result = run(**vars(args))
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
        parser.error(str(exc))
    print(f"{len(result['cases'])} input cases, three directions each, three languages")


if __name__ == "__main__":
    main()
