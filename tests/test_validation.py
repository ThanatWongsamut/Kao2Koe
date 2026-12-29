"""Audit the frozen M1.7 decisions with public tables only."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kao2koe import validation as v
from kao2koe.robustness import ALTERNATIVES, SPEC, variant_jobs
from kao2koe.selection import priority


class ValidationTests(unittest.TestCase):
    def test_failure_preservation_is_opt_in(self):
        import numpy as np
        from kao2koe.pilot import measure
        quiet = np.full(48000, 1e-5)
        with self.assertRaises(ValueError):
            measure(quiet, 48000)
        self.assertTrue(measure(quiet, 48000, record_quiet=True)["near_silent"])
        with self.assertRaises(ValueError):
            measure(np.zeros_like(quiet), 48000, record_quiet=True)

    def test_grid(self):
        v.verify_baseline()
        grid = list(v.jobs(v.read_json(v.HOLDOUT), 10))
        self.assertEqual(len({r["clip"] for r in grid}), 1080)
        self.assertEqual(Counter(r["voice"] for r in grid), dict.fromkeys(v.VOICES, 90))
        self.assertEqual(Counter((r["source"], r["target"]) for r in grid),
                         {(s, t): 120 for s in v.LANGUAGES for t in v.LANGUAGES})
        prior = [*v.jobs(v.read_json(SPEC)), *variant_jobs(v.read_json(ALTERNATIVES))]
        normalize = lambda row: (row["target"], tuple(v.units(row["text"], row["target"], True)))
        heldout = set(map(normalize, grid))
        self.assertEqual(len(heldout), 30)
        self.assertFalse(heldout.intersection(map(normalize, prior)))
        with self.assertRaises(ValueError):
            list(v.jobs(v.read_json(SPEC), 10))

    def test_separate_sensitivity(self):
        spec = v.verify_baseline()
        for lang, a, b in [("ja", "五月五日", "5月5日"), ("en", "May fifth", "May 5th"),
                           ("th", "วันที่ห้า", "วันที่ 5")]:
            rules = spec["sensitivity"][lang]["date"]
            self.assertNotEqual(v.units(a, lang, True), v.units(b, lang, True))
            self.assertEqual(v.sensitivity(a, lang, rules), v.sensitivity(b, lang, rules))
        self.assertNotEqual(v.sensitivity("6月5日", "ja", spec["sensitivity"]["ja"]["date"]),
                            v.units("五月五日", "ja", True))

    def test_evidence(self):
        rows = v.read_candidates(v.ROOT / "candidates.csv")
        spec = v.verify_baseline()
        with self.assertRaises(ValueError):
            v.check_rows(rows[:-1], v.ROOT, spec)
        v.check_rows(rows, v.ROOT, spec)
        tables = v.tables(rows)
        with TemporaryDirectory() as folder:
            for name, data in tables.items():
                path = Path(folder) / (name + ".csv")
                v.write_table(path, data)
                self.assertEqual(path.read_bytes(), (v.ROOT / path.name).read_bytes())
        sets = v.buckets(rows, "voice", "target", "line")
        self.assertEqual(len(sets), 360)
        self.assertEqual(len(tables["choices"]), 1800)
        for r in tables["choices"]:
            if r["policy"] == "three":
                trio = sets[r["voice"], r["target"], r["line"]]
                self.assertEqual(r["clip"], min(trio, key=priority)["clip"])
        for summary in tables["policies"]:
            if summary["scope"] == "total":
                self.assertEqual(summary["n"], 360)
        for r in tables["raw"]:
            if r["scope"] == "direction":
                self.assertEqual(r["n"], 120)

    def test_listening_sample(self):
        order = list(v.listen_order(v.read_table(v.ROOT / "choices.csv")))
        self.assertEqual(len(order), 30)
        self.assertEqual({r["first"].split("_")[0] for r in order}, set(v.VOICES))
        self.assertEqual(len({r["text"] for r in order}), 30)
        for expected, row in zip(order, v.read_table(v.ROOT / "listening.csv"), strict=True):
            for k, val in expected.items():
                self.assertEqual(str(val), row[k])
            self.assertIn(row["clearer"], ["first", "second", "tie"])
            self.assertTrue(row["note"].strip())
            if row["first"] == row["second"]:
                self.assertEqual(row["clearer"], "tie")
