"""Check M1.4 using public scores only, without audio or checkpoints."""
from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np

from kao2koe import encoders as enc
from kao2koe.benchmark import VOICES
from kao2koe.pilot import digest

ROOT = Path(__file__).resolve().parents[1] / "experiments"
M13 = ROOT / "m1_3_benchmark"
M14 = ROOT / "m1_4_encoders"


class TestEncoders(unittest.TestCase):
    def test_guard_rejects_replacement_even_if_local_metadata_matches(self):
        with patch.object(enc, "DESIGN", M13 / "design.json"), \
                patch.object(enc, "collect", return_value=({}, {"en1": {"sha256": "replaced"}})):
            with self.assertRaisesRegex(ValueError, "published M1.3 manifest"):
                enc.frozen_inputs(M13)

    def test_paired_disagreements(self):
        rows = [dict(wavlm_rank12=a, ecapa_rank12=b, wavlm_winner=x, ecapa_winner=y)
                for a, b, x, y in [(1, 1, "a", "a"), (2, 1, "b", "a"), (1, 2, "a", "b"),
                                   (2, 3, "c", "c"), (3, 2, "b", "c")]]
        self.assertEqual(enc.agreement(rows), dict(both_correct=1, wavlm_only=1, ecapa_only=1,
                                                   both_missed=2, same_winner=2))

    def test_score_matrices_and_manifest(self):
        for name, expected in enc.BASELINE.items():
            self.assertEqual(digest(M13 / name), expected)
        clips = [r["clip"] for r in enc.read_table(M13 / "clips.csv")]
        for root in (M13, M14):
            data = enc.read_matrix(root / "scores.csv")
            self.assertEqual(set(data), set(clips))
            values = np.array([[data[i][j] for j in clips] for i in clips])
            self.assertEqual(values.shape, (48, 48))
            np.testing.assert_array_equal(values, values.T)
            np.testing.assert_array_equal(values.diagonal(), np.ones(48))
            self.assertLessEqual(np.abs(values).max(), 1)
            self.assertGreater(np.linalg.eigvalsh(values).min(), -3e-5)

    def test_published_tables(self):
        wavlm, ecapa = (enc.read_matrix(root / "scores.csv") for root in (M13, M14))
        pairs, cells, groups = enc.compare(wavlm, ecapa)
        outputs = enc.output_matches(wavlm, ecapa)
        for name, results, n in (("trials", pairs, 36), ("cells", cells, 9),
                                 ("output_matches", outputs, 72)):
            self.assertEqual(len(results), n)
            saved = enc.read_table(M14 / f"{name}.csv")
            for row, original in zip(results, saved, strict=True):
                for k, v in row.items():
                    if isinstance(v, float):
                        self.assertAlmostEqual(v, float(original[k]), delta=1.6e-6)
                    else:
                        self.assertEqual(str(v), original[k])
        report = enc.read_json(M14 / "summary.json")
        self.assertEqual(report["paired"], groups["paired"])
        self.assertEqual(report["m13_sha256"], enc.BASELINE)
        for model in ("wavlm", "ecapa"):
            for group, values in groups[model].items():
                for k, v in values.items():
                    self.assertAlmostEqual(v, report[model][group][k], delta=1.6e-6)
            self.assertEqual(sum(r[model + "_rank"] == 1 for r in outputs),
                             report["output_only"][model])
        for row in outputs:
            voice, lang = row["query"].split("_")
            self.assertNotEqual(lang, row["candidate_language"])
            self.assertIn(voice, VOICES)
        for r, old in zip(pairs, enc.read_table(M13 / "trials.csv"), strict=True):
            self.assertEqual(r["wavlm_rank12"], int(old["rank12"]))
            self.assertEqual(r["wavlm_rank4"], int(old["rank4"]))
            self.assertEqual(r["wavlm_nearest_other"], old["nearest_other"])
