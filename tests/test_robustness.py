"""Verify the frozen M1.5 grid, raw scores and transcript metrics without private files."""
from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import patch

from kao2koe.encoders import read_table
from kao2koe.robustness import VOICES, LANGUAGES, jobs, listening_sample, read_json
from kao2koe import robustness_results as results

ROOT = Path(__file__).resolve().parents[1] / "experiments/m1_5_robustness"
SPEC = ROOT / "scripts.json"


class TestRobustness(unittest.TestCase):
    def test_matched_design(self):
        spec = read_json(SPEC)
        grid = list(jobs(spec))
        self.assertEqual(len({j["clip"] for j in grid}), 540)
        self.assertEqual(Counter(j["voice"] for j in grid), {k: 45 for k in VOICES})
        self.assertEqual(Counter(j["target"] for j in grid), {k: 180 for k in LANGUAGES})
        sample = list(listening_sample(spec))
        self.assertEqual([r["clip"] for r in read_table(ROOT / "listening.csv")], sample)
        selected = [r for r in grid if r["clip"] in sample]
        self.assertEqual(len(selected), 45)
        self.assertEqual(len({(r["line"], r["source"], r["target"]) for r in selected}), 45)
        self.assertEqual(set(Counter(r["seed"] for r in selected).values()), {15})
        self.assertEqual({r["voice"] for r in selected}, set(VOICES))

    def test_bad_grid(self):
        for kind in ("repeat", "blank", "count"):
            spec = read_json(SPEC)
            if kind == "repeat":
                spec["seeds"][0] = spec["seeds"][1]
            elif kind == "blank":
                spec["lines"][0]["ja"] = " "
            else:
                spec["lines"].pop()
            with self.assertRaises(ValueError):
                list(jobs(spec))
        with self.assertRaises(ValueError), patch.object(results, "SPEC", SPEC):
            results.summarize([])

    def test_recognition_metrics(self):
        self.assertEqual(results.distance("kitten", "sitting"), 3)
        self.assertEqual(results.distance("abc", ""), 3)
        self.assertEqual(results.quality("Go, now!", "go now", "en")["exact"], 1)
        self.assertEqual(results.quality("go home", "go", "en")["edits"], 1)
        for a, b, lang in [("九時", "９時", "ja"), ("เก้า", "9", "th"),
                           ("nine", "9", "en"), ("雨がやんだ", "雨が止んだ", "ja")]:
            q = results.quality(a, b, lang)
            self.assertEqual((q["exact"], q["reading_match"]), (0, 1))
        self.assertEqual(results.quality("ไข่", "ใคร", "th")["reading_match"], 0)

    def test_public_results(self):
        expected = list(jobs(read_json(SPEC)))
        published = read_table(ROOT / "trials.csv")
        self.assertEqual(len(set(r["sha256"] for r in published)), 540)
        tables = {m: read_table(ROOT / f"{m}.csv") for m in results.MODELS}
        rebuilt = []
        for i, (job, row) in enumerate(zip(expected, published, strict=True)):
            record = dict(job, detected=row["detected"], at_cap=int(row["at_cap"]))
            record.update(results.quality(job["text"], row["transcript"], job["target"]))
            for m, table in tables.items():
                self.assertEqual(len(table), 540)
                scores = table[i]
                self.assertEqual((scores["clip"], scores["sha256"]), (job["clip"], row["sha256"]))
                values = {v: float(scores[v]) for v in VOICES}
                self.assertTrue(all(-1 <= v <= 1 for v in values.values()))
                record.update(results.identity(values, job["voice"], m))
            for k, value in record.items():
                if isinstance(value, float):
                    self.assertAlmostEqual(value, float(row[k]), places=6)
                else:
                    self.assertEqual(str(value), row[k])
            rebuilt.append(record)
        with patch.object(results, "SPEC", SPEC):
            self.assertEqual(results.summarize(rebuilt), read_json(ROOT / "summary.json"))
        for name, keys in (("cells", ["source", "target"]), ("languages", ["target"]),
                           ("seeds", ["seed"]), ("voices", ["voice"]),
                           ("sentences", ["line", "target"]), ("triplets", ["voice", "target", "line"])):
            computed = results.grouped(rebuilt, *keys)
            for new, old in zip(computed, read_table(ROOT / (name + ".csv")), strict=True):
                for k, v in new.items():
                    if isinstance(v, float):
                        self.assertAlmostEqual(v, float(old[k]), places=6)
                    else:
                        self.assertEqual(str(v), old[k])
