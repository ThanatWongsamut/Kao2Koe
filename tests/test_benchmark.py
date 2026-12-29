"""Offline M1.3 tests with generated tones in temporary directories."""
import contextlib
import io
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from kao2koe.benchmark import (
    LANGUAGES, VOICES, aggregate, collect, job, rank, synthesize, trials, validate,
)


class TestBenchmark(unittest.TestCase):
    def setUp(self):
        spec = Path(__file__).resolve().parents[1] / "experiments/m1_3_benchmark/design.json"
        self.config = json.loads(spec.read_text(encoding="utf-8"))
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.calls = []

        class Fake:
            rate = 48000

            def generate(_, text, seed, reference):
                self.calls.append((text, seed, reference))
                return np.random.default_rng(seed).uniform(-0.1, 0.1, 32000)

        self.factory = lambda *_: Fake()

    def run_phase(self, design):
        with contextlib.redirect_stdout(io.StringIO()):
            synthesize(self.root, self.config, design, True, factory=self.factory)

    def test_validate(self):
        validate(self.config)
        voices = self.config["voices"]
        voices["th2"][0] = voices["th1"][0] + 1
        with self.assertRaises(ValueError):
            validate(self.config)
        del voices["th2"]
        with self.assertRaises(ValueError):
            validate(self.config)

    def test_grid_and_resume(self):
        self.run_phase(True)
        self.assertEqual(len(self.calls), 12)
        self.run_phase(False)
        for i, (voice, target) in enumerate(product(VOICES, LANGUAGES), 12):
            self.assertEqual(self.calls[i], (*job(self.config, voice, target),
                                            self.root / voice / "reference.wav"))
        self.run_phase(False)
        self.assertEqual(len(self.calls), 48)
        clips, meta = collect(self.root, self.config)
        self.assertEqual(len(clips), 48)
        self.assertEqual(meta["en3_ja"]["reference_sha256"], meta["en3"]["sha256"])
        path = self.root / "ja2/th.json"
        row = json.loads(path.read_text())
        row["reference_sha256"] = meta["ja3"]["sha256"]
        path.write_text(json.dumps(row))
        with self.assertRaises(ValueError):
            collect(self.root, self.config)

    def test_changed_reference(self):
        self.run_phase(True)
        (self.root / "en4/reference.wav").write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            self.run_phase(False)
        self.assertEqual(len(self.calls), 12)

    def test_ties_and_negative_scores(self):
        self.assertEqual(rank({"a": 0.5, "b": 0.5, "c": -1}, "a", "abc"), (2, "b", 0))
        self.assertEqual(rank({"a": -0.5, "b": -0.75}, "a", "ab"), (1, "b", 0.25))

    def test_distractor_pool_and_denominators(self):
        matrix = {f"{v}_{t}": {ref: float(v == ref) for ref in VOICES}
                  for v, t in product(VOICES, LANGUAGES)}
        matrix["th1_en"]["th1"] = 0.5
        matrix["th1_en"]["ja3"] = 0.75
        matrix["th1_en"]["th2"] = 0.25
        rows = trials(matrix)
        miss = next(r for r in rows if r["rank12"] > 1)
        self.assertEqual((miss["rank4"], miss["nearest_other"], miss["margin12"]), (1, "ja3", -0.25))
        cells, summary = aggregate(rows)
        self.assertEqual(len(cells), 9)
        self.assertTrue(all(c["n"] == 4 for c in cells))
        self.assertEqual(summary["all"]["n"], 36)
        self.assertEqual(summary["cross"]["top1_12"], 23)
        self.assertEqual(summary["cross"]["top1_4"], 24)
        self.assertEqual(summary["same"]["top1_12"], 12)
        with self.assertRaises(ValueError):
            aggregate(rows[:-1] + [rows[0]])

    def test_published_matrices(self):
        import csv
        from kao2koe.pilot import digest

        root = Path(__file__).resolve().parents[1] / "experiments/m1_3_benchmark"

        def read(name):
            with (root / name).open(encoding="utf-8") as f:
                return list(csv.DictReader(f))

        report = json.loads((root / "summary.json").read_text())
        self.assertEqual(report["design_sha256"], digest(root / "design.json"))
        clips = {row["clip"]: row for row in read("clips.csv")}
        self.assertEqual(len({r["sha256"] for r in clips.values()}), 48)
        self.assertEqual(len(read("references.csv")), 66)
        self.assertEqual({r["clip"] for r in read("transcripts.csv")}, set(clips))
        data = read("scores.csv")
        matrix = {r["clip"]: {k: float(v) for k, v in r.items() if k != "clip"} for r in data}
        self.assertEqual(set(matrix), set(clips))
        scores = np.array([[r[key] for key in clips] for r in matrix.values()])
        np.testing.assert_array_equal(np.diag(scores), np.ones(48))
        np.testing.assert_array_equal(scores, scores.T)
        self.assertLessEqual(np.abs(scores).max(), 1)
        rows = trials(matrix)
        cells, groups = aggregate(rows)
        self.assertEqual(len(read("trials.csv")), 36)
        self.assertEqual(len(read("cells.csv")), 9)
        for actual, saved in [(rows, read("trials.csv")), (cells, read("cells.csv"))]:
            for r, s in zip(actual, saved, strict=True):
                for key, value in r.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(value, float(s[key]), delta=1.6e-6)
                    else:
                        self.assertEqual(str(value), s[key])
        for label, group in groups.items():
            for key, value in group.items():
                self.assertAlmostEqual(value, report["groups"][label][key], delta=1.6e-6)
        for voice, target in product(VOICES, LANGUAGES):
            clip = clips[f"{voice}_{target}"]
            self.assertEqual(clip["reference_sha256"], clips[voice]["sha256"])
