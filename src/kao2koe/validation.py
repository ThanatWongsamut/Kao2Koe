"""M1.7 frozen multi-seed validation on previously unused scripts."""
import argparse
import random
from collections import Counter
from pathlib import Path

from .benchmark import write_table
from .encoders import read_table
from .robustness import DESIGN, HOLDOUT, LANGUAGES, VOICES, digest, jobs, read_json
from .robustness_results import distance, identity, join, units
from .selection import SEEDS, buckets, candidate, compare, read_candidates as read_m16, select

ROOT = HOLDOUT.parent
RUN = Path("runs/m1.7")


def verify_baseline():
    baseline = read_json(ROOT / "baseline.json")
    if (digest(HOLDOUT) != baseline["scripts_sha256"]
            or digest(ROOT / "protocol.md") != baseline["protocol_sha256"]):
        raise ValueError("Validation design changed")
    for module, checksum in baseline["code_sha256"].items():
        if digest(Path(__file__).with_name(module + ".py")) != checksum:
            raise ValueError(f"Frozen module changed: {module}")
    cfg = read_json(DESIGN)
    original = {r["clip"]: r["sha256"] for r in read_table(DESIGN.with_name("clips.csv"))
                if r["clip"] in VOICES}
    if (baseline["reference_sha256"] != original or
            any(cfg[k] != baseline["inference"][k] for k in
                ("model", "revision", "cfg_value", "inference_timesteps")) or
            baseline["inference"]["seeds"] != list(SEEDS) or
            read_json(HOLDOUT)["seeds"] != list(SEEDS)):
        raise ValueError("Frozen voices, generator or seeds changed")
    return baseline


def from_run(baseline, run):
    for row in join(baseline, run):
        audit = read_json(run / "audit" / (row["clip"] + ".json"))
        info = read_json(run / "audio" / (row["clip"] + ".json"))
        yield dict(**candidate(row, audit), rms_dbfs=float(info["rms_dbfs"]),
                   near_silent=int(info.get("near_silent", False)))


def read_candidates(path):
    rows = read_m16(path)
    for r in rows:
        r["rms_dbfs"] = float(r["rms_dbfs"])
        r["near_silent"] = int(r["near_silent"])
    return rows


def sensitivity(text, lang, rules):
    # Applied only in the separate spelling sensitivity column.
    parts = units(text, lang, True)
    if lang == "en":
        return [dict(rules).get(word, word) for word in parts]
    value = "".join(parts)
    for before, after in rules:
        value = value.replace(before, after)
    return list(value)


def indexed(table):
    rows = read_table(table)
    result = {r["clip"]: r for r in rows}
    if len(rows) != len(result):
        raise ValueError("Duplicate score row")
    return result


def check_rows(rows, matrices, spec):
    expected = list(jobs(read_json(HOLDOUT), 10))
    if len(rows) != len(expected) or len({row["sha256"] for row in rows}) != len(expected):
        raise ValueError("Expected 1,080 distinct takes")
    scores = {m: indexed(matrices / (m + ".csv")) for m in ("wavlm", "ecapa")}
    if any(len(table) != len(expected) for table in scores.values()):
        raise ValueError("Incorrect matrix size")
    for row, job in zip(rows, expected, strict=True):
        if any(row[k] != job[k] for k in ("clip", "seed", "voice", "target", "line", "text")):
            raise ValueError("Candidate does not match the held-out grid")
        if row["form"] != "original" or row["canonical"] != job["text"]:
            raise ValueError("Unexpected alternative")
        if row["near_silent"] != int(row["rms_dbfs"] < -60):
            raise ValueError("Incorrect silence flag")
        for model, table in scores.items():
            r = table[row["clip"]]
            values = {v: float(r[v]) for v in VOICES}
            if r["sha256"] != row["sha256"] or not all(-1 <= x <= 1 for x in values.values()):
                raise ValueError("Recording mismatch or invalid cosine")
            result = identity(values, row["voice"], model)
            for key in ("_rank", "_margin"):
                if result[model + key + "12"] != row[model + key]:
                    raise ValueError("Incorrect rank or margin")
        lang = row["target"]
        rules = spec["sensitivity"][lang].get(row["line"], [])
        ref = units(row["text"], lang, True)
        for name in ("medium", "small"):
            edits = distance(ref, units(row[name], lang, True))
            if (row[name+"_edits"], row[name+"_match"]) != (edits, int(edits == 0)):
                raise ValueError("Transcript score changed")
            row[name+"_sensitivity"] = int(sensitivity(row["text"], lang, rules)
                                             == sensitivity(row[name], lang, rules))
        row["ref_units"] = len(ref)


def summarize(scope, group, policy, pairs):
    values = compare(pairs)
    selected = [r for r, _ in pairs]
    costs = len(pairs) * (3 if policy in ("speaker", "three") else 1)
    result = dict(scope=scope, group=group, policy=policy, renders=costs, **values)
    result["cap_hits"] = sum(r["at_cap"] for r in selected)
    result["near_silent"] = sum(r["near_silent"] for r in selected)
    for name in ("medium", "small"):
        result[name+"_sensitivity"] = sum(r[name+"_sensitivity"] for r in selected)
        if len({r["target"] for r in selected}) == 1:
            rate = result[name+"_edits"] / sum(r["ref_units"] for r in selected)
        else:
            rate = ""
        result[name+"_error_rate"] = rate
    return result


def tables(rows):
    choices, groups, pool = [], {}, {}
    for (voice, target, line), trio in buckets(rows, "voice", "target", "line").items():
        if sorted(r["seed"] for r in trio) != list(SEEDS):
            raise ValueError("Invalid seed pool")
        base = next(r for r in trio if r["seed"] == 42)
        sections = [("total", "all"), ("target", target), ("direction", voice[:2]+"_"+target),
                    ("transfer", "same" if voice[:2] == target else "cross"),
                    ("script", target+"_"+line), ("voice", voice)]
        for area in sections:
            pool.setdefault(area, []).extend((r, r) for r in trio)
        for method, r, cost in select(trio):
            choices.append(dict(voice=voice, target=target, line=line, policy=method,
                                cost=cost, clip=r["clip"], seed=r["seed"],
                                medium_match=r["medium_match"], small_match=r["small_match"],
                                ecapa_rank=r["ecapa_rank"], wavlm_rank=r["wavlm_rank"],
                                review=int(r["ecapa_rank"] != 1 or not r["medium_match"])))
            for area in sections:
                groups.setdefault((*area, method), []).append((r, base))
    summaries = [summarize(*key, pairs) for key, pairs in groups.items()]
    raw = [summarize(*key, "all_takes", pairs) for key, pairs in pool.items()]
    return dict(choices=choices, policies=summaries, raw=raw)


def listen_order(choices):
    """Audition one shuffled seed-42/selected pair per output and line."""
    picks = {(r["voice"], r["target"], r["line"], r["policy"]): r["clip"] for r in choices}
    rng = random.Random(1707)
    for i, line in enumerate(read_json(HOLDOUT)["lines"]):
        for j, target in enumerate(LANGUAGES):
            voice = LANGUAGES[(i + j) % 3] + str((i + 2*j) % 4 + 1)
            pair = [picks[voice, target, line["id"], k] for k in ("42", "three")]
            rng.shuffle(pair)
            yield dict(number=i*3+j+1, text=line[target], first=pair[0], second=pair[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--baseline", type=Path, default=Path("runs/m1.3"))
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spec = verify_baseline()
    rows = (read_candidates(ROOT / "candidates.csv") if args.public
            else list(from_run(args.baseline, args.run)))
    raw = [r.copy() for r in rows]
    check_rows(rows, ROOT if args.public else args.run, spec)
    reports = tables(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    write_table(args.out / "candidates.csv", raw)
    for key, items in reports.items():
        write_table(args.out / (key + ".csv"), items)
    print("Selected seed counts", Counter(r["seed"] for r in reports["choices"] if r["policy"] == "three"))


if __name__ == "__main__":
    main()
