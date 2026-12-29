"""Join M1.5 results by recording digest and compute speaker and speech diagnostics."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import unicodedata

from .benchmark import rank, write_table
from .encoders import read_table
from .robustness import RUN, SPEC, VOICES, checked_run, digest, jobs, read_json, references, save_json, verified

MODELS = ("wavlm", "ecapa")


def units(text, lang, readings=False):
    # Literal mode keeps numbers and orthography. Reading mode permits only listed
    # alternatives. Neither mode claims to measure phonemes, pitch accent or tone.
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(c for c in text if not unicodedata.category(c).startswith("P"))
    if readings:
        if lang == "en":
            text = " ".join("nine" if w == "9" else w for w in text.split())
        if lang == "th":
            text = text.replace("๙", "เก้า").replace("9", "เก้า")
        if lang == "ja":
            for a, b in [("9時", "九時"), ("やんだ", "止んだ"), ("そば", "側"),
                         ("テーブル", "てーぶる"), ("ドア", "どあ"),
                         ("気をつけて", "気を付けて"), ("来る", "くる"),
                         ("卵", "たまご"), ("買ってきて", "買って来て"),
                         ("かぎ", "鍵"), ("かってきて", "買って来て"),
                         ("おいておいた", "置いておいた"), ("玉子", "たまご"),
                         ("朝くじ", "朝九時")]:
                text = text.replace(a, b)
    return text.split() if lang == "en" else list("".join(text.split()))


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j]+1, row[j-1]+1, prev[j-1]+(x != y)))
        prev = row
    return prev[-1]


def quality(text, transcript, lang):
    target, heard = [units(t, lang) for t in (text, transcript)]
    alternate = [units(t, lang, True) for t in (text, transcript)]
    return dict(exact=int(target == heard), reading_match=int(alternate[0] == alternate[1]),
                edits=distance(target, heard), units=len(target))


def identity(scores, voice, model):
    result = {model + "_cosine": scores[voice]}
    for n, pool in [(12, VOICES), (4, [v for v in VOICES if v[:2] == voice[:2]])]:
        pos, rival, margin = rank(scores, voice, pool)
        result.update({f"{model}_rank{n}": pos, f"{model}_rival{n}": rival,
                       f"{model}_margin{n}": round(margin, 6)})
    return result


def join(folder, run):
    references(folder)
    grid = checked_run(run)
    tables = {}
    for model in MODELS:
        scores = read_table(run / (model + ".csv"))
        table = {r["clip"]: r for r in scores}
        if len(scores) != len(grid) or set(table) != {j["clip"] for j in grid}:
            raise ValueError("Missing or duplicated trials")
        tables[model] = table
    refs = {voice: digest(folder / voice / "reference.wav") for voice in VOICES}
    rows = []
    for job in grid:
        clip, voice = job["clip"], job["voice"]
        _, info = verified(run, job)
        speech = read_json(run / "whisper" / (clip + ".json"))
        if info["reference_sha256"] != refs[voice] or speech["sha256"] != info["sha256"]:
            raise ValueError(f"Reference or transcript mismatch for {clip}")
        row = dict(**job, **speech, seconds=info["seconds"], at_cap=int(info["at_cap"]))
        row.update(quality(job.get("canonical", job["text"]), speech["transcript"], job["target"]))
        for model in MODELS:
            scores = tables[model][clip]
            if scores["sha256"] != info["sha256"]:
                raise ValueError("Wrong scoring input")
            s = {v: float(scores[v]) for v in VOICES}
            if not all(-1 <= value <= 1 for value in s.values()):
                raise ValueError("Invalid similarity")
            row.update(identity(s, voice, model))
        rows.append(row)
    return rows


def stats(rows):
    result = dict(n=len(rows), language=sum(r["target"] == r["detected"] for r in rows),
                  exact=sum(r["exact"] for r in rows), reading_match=sum(r["reading_match"] for r in rows),
                  at_cap=sum(r["at_cap"] for r in rows))
    if len({r["target"] for r in rows}) == 1:
        result["error_rate"] = round(sum(r["edits"] for r in rows)/sum(r["units"] for r in rows), 6)
    for m in MODELS:
        for n in (4, 12):
            result[f"{m}_top{n}"] = sum(r[f"{m}_rank{n}"] == 1 for r in rows)
        result[m+"_cosine"] = round(mean(r[m+"_cosine"] for r in rows), 6)
        result[m+"_margin"] = round(mean(r[m+"_margin12"] for r in rows), 6)
    result["both"] = sum(r["wavlm_rank12"] == r["ecapa_rank12"] == 1 for r in rows)
    result["neither"] = sum(min(r["wavlm_rank12"], r["ecapa_rank12"]) > 1 for r in rows)
    return result


def grouped(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return [dict(zip(keys, ids), **stats(group)) for ids, group in groups.items()]


def summarize(rows):
    grid = list(jobs(read_json(SPEC)))
    expected = Counter(j["clip"] for j in grid)
    if Counter(r["clip"] for r in rows) != expected:
        raise ValueError("Incomplete or duplicate trials")
    summary = {}
    for name, flag in (("all", None), ("same", True), ("cross", False)):
        subset = [r for r in rows if flag is None or (r["source"] == r["target"]) == flag]
        summary[name] = stats(subset)
        triples = grouped(subset, "voice", "line", "target")
        if not all(t["n"] == 3 for t in triples):
            raise ValueError("Expected complete seed triplets")
        summary[name]["triplets"] = len(triples)
        for metric in ("wavlm_top12", "ecapa_top12", "exact"):
            summary[name][metric+"_histogram"] = [sum(t[metric] == k for t in triples) for k in range(4)]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--baseline", type=Path, default=Path("runs/m1.3"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.run / "report"
    rows = join(args.baseline, args.run)
    result = summarize(rows)
    out.mkdir(parents=True, exist_ok=False)
    write_table(out / "trials.csv", rows)
    for label, fields in [("cells", ["source", "target"]), ("languages", ["target"]),
                          ("sentences", ["line", "target"]), ("voices", ["voice"]),
                          ("seeds", ["seed"]), ("triplets", ["voice", "target", "line"])]:
        write_table(out / (label + ".csv"), grouped(rows, *fields))
    save_json(out / "summary.json", result)
    print(result)


if __name__ == "__main__":
    main()
