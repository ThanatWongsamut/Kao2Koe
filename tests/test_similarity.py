"""Metric checks that require neither weights nor participant data."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from kao2koe.similarity import cosine_matrix, evaluate, summary


class TestSimilarity(unittest.TestCase):
    def test_cosine_has_unit_diagonal_and_keeps_negative_values(self):
        scores = cosine_matrix([[3, 4], [6, 8], [-3, -4], [-4, 3]])
        np.testing.assert_allclose(scores, scores.T)
        np.testing.assert_allclose(np.diag(scores), 1)
        np.testing.assert_allclose(scores[0], [1, 1, -1, 0], atol=1e-12)

    def test_invalid_embedding(self):
        for bad in ([[0, 0]], [[np.nan, 1]], [[np.inf, 1]], [1, 1]):
            with self.assertRaises(ValueError):
                cosine_matrix(bad)

    def test_panel_means_and_strongest_control(self):
        names = ["reference", "th", "en", "ja", "th7", "control_a", "control_b"]
        scores = cosine_matrix([[1, 0], [0, 1], [1, 0], [1, 0], [1, 0], [0, 1], [-1, 0]])
        panels = summary(names, scores)
        self.assertEqual(panels["first"]["mean_reference"], 0.666667)
        self.assertEqual(panels["first"]["mean_between_outputs"], 0.333333)
        self.assertEqual(panels["listening"]["mean_between_outputs"], 1.0)
        self.assertEqual(panels["first"]["margin_vs_same_brief"]["th"], -1.0)
        self.assertEqual(panels["listening"]["margin_vs_same_brief"]["th7"], 1.0)

    def test_published_results(self):
        root = Path(__file__).resolve().parents[1] / "experiments/m1_2_similarity"
        report = json.loads((root / "summary.json").read_text())
        for label, count in (("full", 16), ("center_2s", 15)):
            with (root / f"{label}.csv").open(newline="") as f:
                header, *rows = csv.reader(f)
            names = header[1:]
            self.assertEqual(len(names), count)
            self.assertEqual(names, [row[0] for row in rows])
            eligible = {k for k, duration in report["duration_s"].items()
                        if label == "full" or duration >= 2}
            self.assertEqual(set(names), eligible)
            scores = np.array([row[1:] for row in rows], dtype=float)
            np.testing.assert_array_equal(scores, scores.T)
            np.testing.assert_array_equal(np.diag(scores), np.ones(count))
            self.assertTrue((np.abs(scores) <= 1).all())
            panels = summary(names, scores)
            for panel in ("first", "listening"):
                expected = report[label][panel]
                actual = panels[panel]
                self.assertEqual(list(actual["clips"]), expected["clips"])
                # Each published cosine has already been rounded to six places.
                for key in ("mean_reference", "mean_between_outputs"):
                    self.assertAlmostEqual(actual[key], expected[key], delta=1.1e-6)
                for key in ("margin_vs_same_brief", "margin_vs_changed_brief"):
                    for clip in expected["clips"]:
                        self.assertAlmostEqual(actual[key][clip], expected[key][clip], delta=1.6e-6)

    def test_no_substitution_for_missing_retry(self):
        results = summary(["reference", "th", "en", "ja"], np.eye(4))
        self.assertEqual(set(results), {"first"})
        self.assertNotIn("margin_vs_same_brief", results["first"])

    def test_sampling_and_crop(self):
        try:
            import scipy.signal
        except ImportError:
            self.skipTest("Install the similarity extra to test resampling")
        samples = {name: np.ones(144000) for name in ("reference", "th", "en", "ja")}
        samples["th4"] = np.ones(48000)
        lengths = []

        def encoder(audio):
            lengths.append(len(audio))
            return [1, 0]

        results = evaluate(samples, encoder)
        self.assertEqual(lengths, [48000] * 4 + [16000] + [32000] * 4)
        self.assertIn("th4", results["full"][0])
        self.assertNotIn("th4", results["center_2s"][0])
