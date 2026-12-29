"""M1.6 paired input comparisons and automatic selection on fixed candidate pools."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .benchmark import write_table
from .encoders import read_table
from .robustness import ALTERNATIVES, SPEC, jobs, read_json, variant_jobs
from .robustness_results import distance, join, units

ROOT = ALTERNATIVES.parent
SEEDS = (42, 1729, 2026)
FORMS = ("original", "a", "b")
# Literal substring checks after the same normalization as sentence matching.
PHRASES = {
    ("th", "keys"): ("กุญแจ", "โต๊ะ"),
    ("th", "time"): ("พรุ่งนี้", "เก้าโมง"),
    ("th", "shop"): ("ช่วยซื้อ", "ไข่"),
    ("ja", "time"): ("朝", "九時"),
    ("ja", "shop"): ("お米", "買ってきてください"),
    ("ja", "train"): ("気をつけて", "電車"),
}


def candidate(row, audit):
    """Always score against the canonical spoken line, even for nonstandard TTS input."""
    if row["sha256"] != audit["sha256"]:
        raise ValueError("Audit does not match the waveform")
    lang = row["target"]
    target = row.get("canonical", row["text"])
    ref = units(target, lang, True)
    result = dict(clip=row["clip"], voice=row["voice"], target=lang,
                  line=row.get("base", row["line"]), form=row.get("variant", "original"),
                  seed=int(row["seed"]), canonical=target, text=row["text"],
                  seconds=float(row["seconds"]), at_cap=int(row["at_cap"]), sha256=row["sha256"])
    for name, source in [("medium", row), ("small", audit)]:
        text = source["transcript"]
        edits = distance(ref, units(text, lang, True))
        result.update({name: text, name+"_edits": edits, name+"_match": int(edits == 0)})
    for name in ("ecapa", "wavlm"):
        result[name+"_rank"] = int(row[name+"_rank12"])
        result[name+"_margin"] = float(row[name+"_margin12"])
    return result


def from_runs(baseline, original, alternatives):
    frozen = read_table(SPEC.with_name("trials.csv"))
    for run, expected in [(original, frozen), (alternatives, None)]:
        records = join(baseline, run)
        if expected is not None:
            for row, saved in zip(records, expected, strict=True):
                for k, value in row.items():
                    actual = f"{value:.6f}" if isinstance(value, float) else str(value)
                    if actual != saved[k]:
                        raise ValueError(f"Original changed: {row['clip']} {k}")
        for row in records:
            audit = read_json(run / "audit" / (row["clip"] + ".json"))
            yield candidate(row, audit)


def read_candidates(path):
    rows = read_table(path)
    for row in rows:
        for key in ("seed", "at_cap", "medium_edits", "medium_match", "small_edits",
                    "small_match", "ecapa_rank", "wavlm_rank"):
            row[key] = int(row[key])
        for key in ("seconds", "ecapa_margin", "wavlm_margin"):
            row[key] = float(row[key])
    return rows


def validate(rows):
    expected = [*jobs(read_json(SPEC)), *variant_jobs(read_json(ALTERNATIVES))]
    index = {r["clip"]: r for r in rows}
    if len(rows) != len(expected) or set(index) != {j["clip"] for j in expected}:
        raise ValueError("Missing or duplicated candidates")
    for j in expected:
        r = index[j["clip"]]
        for field in ("target", "voice", "seed", "text"):
            if r[field] != j[field]:
                raise ValueError(f"Wrong {field} in {j['clip']}")
        if (r["canonical"] != j.get("canonical", j["text"]) or
                r["line"] != j.get("base", j["line"]) or r["form"] != j.get("variant", "original")):
            raise ValueError("Changed script or form")
        ref = units(r["canonical"], r["target"], True)
        for name in ("medium", "small"):
            d = distance(ref, units(r[name], r["target"], True))
            if (d, int(d == 0)) != (r[name+"_edits"], r[name+"_match"]):
                raise ValueError("Incorrect transcript metric")


def priority(r):
    # Never use the audit transcript or WavLM for selection.
    return (r["ecapa_rank"] != 1, r["medium_edits"], -r["ecapa_margin"],
            FORMS.index(r["form"]), SEEDS.index(r["seed"]))


def select(rows):
    """Yield each policy, chosen clip and number of renders needed for one script."""
    original = sorted((r for r in rows if r["form"] == "original"), key=lambda r: r["seed"])
    for r in original:
        yield str(r["seed"]), r, 1
    yield "speaker", max(original, key=lambda r: r["ecapa_margin"]), 3
    best = min(original, key=priority)
    yield "three", best, 3
    if len(rows) == 9:
        for form in ("a", "b"):
            yield form, min((r for r in rows if r["form"] == form), key=priority), 3
        winner = min(rows, key=priority)
        yield "nine", winner, 9
        if best["ecapa_rank"] == 1 and best["medium_edits"] == 0:
            yield "adaptive", best, 3
        else:
            yield "adaptive", winner, 9


def buckets(rows, *keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def compare(pairs):
    chosen = [r for r, _ in pairs]
    out = dict(n=len(pairs))
    for name in ("medium", "small"):
        key = name + "_match"
        out[key] = sum(r[key] for r in chosen)
        out[name+"_gains"] = sum(r[key] > ref[key] for r, ref in pairs)
        out[name+"_losses"] = sum(r[key] < ref[key] for r, ref in pairs)
        out[name+"_edits"] = sum(r[name+"_edits"] for r in chosen)
    for name in ("ecapa", "wavlm"):
        out[name+"_first"] = sum(r[name+"_rank"] == 1 for r in chosen)
    out["small_and_wavlm"] = sum(r["small_match"] and r["wavlm_rank"] == 1 for r in chosen)
    out["medium_and_ecapa"] = sum(r["medium_match"] and r["ecapa_rank"] == 1 for r in chosen)
    out["mean_seconds"] = mean(r["seconds"] for r in chosen)
    return out


def reports(rows):
    validate(rows)
    variants, picks, totals, phrases = [], [], [], []
    focused = {(r["target"], r["line"]) for r in rows if r["form"] != "original"}
    for (lang, line), pool in buckets(rows, "target", "line").items():
        if (lang, line) not in focused:
            continue
        base = {(r["voice"], r["seed"]): r for r in pool if r["form"] == "original"}
        for form in FORMS:
            pairs = [(r, base[r["voice"], r["seed"]]) for r in pool if r["form"] == form]
            variants.append(dict(target=lang, line=line, form=form, **compare(pairs)))
            for phrase in PHRASES[lang, line]:
                term = "".join(units(phrase, lang, True))
                counts = {name: sum(term in "".join(units(r[name], lang, True))
                                    for r, _ in pairs) for name in ("medium", "small")}
                phrases.append(dict(target=lang, line=line, form=form, phrase=phrase,
                                    n=len(pairs), **counts))
    scopes = defaultdict(list)
    for (voice, lang, line), pool in buckets(rows, "voice", "target", "line").items():
        ref = next(r for r in pool if r["form"] == "original" and r["seed"] == 42)
        for method, r, cost in select(pool):
            picks.append(dict(voice=voice, target=lang, line=line, policy=method, cost=cost,
                              clip=r["clip"], medium_match=r["medium_match"], small_match=r["small_match"],
                              ecapa_rank=r["ecapa_rank"], wavlm_rank=r["wavlm_rank"]))
            areas = []
            if method in ("42", "1729", "2026", "speaker", "three"):
                areas.extend(["all", "all_"+lang])
            if (lang, line) in focused:
                areas.extend(["focus", "focus_"+lang, lang+"_"+line])
            for area in areas:
                scopes[area, method].append((r, ref, cost))
    for (area, method), group in scopes.items():
        totals.append(dict(scope=area, policy=method, renders=sum(x[2] for x in group),
                           **compare([(r, ref) for r, ref, _ in group])))
    return {"representations": variants, "phrases": phrases, "choices": picks, "policies": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("runs/m1.5"))
    parser.add_argument("--run", type=Path, default=Path("runs/m1.6"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/m1.3"))
    parser.add_argument("--public", action="store_true", help="Use the published candidate table")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = (read_candidates(ROOT / "candidates.csv") if args.public
            else list(from_runs(args.baseline, args.original, args.run)))
    tables = reports(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    write_table(args.out / "candidates.csv", rows)
    for name, table in tables.items():
        write_table(args.out / (name + ".csv"), table)


if __name__ == "__main__":
    main()
