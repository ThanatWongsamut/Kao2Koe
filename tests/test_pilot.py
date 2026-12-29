"""Offline contract tests. The test double produces tones, never research data."""
import json
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from kao2koe.variants import prompt
from kao2koe.verify import verify
from kao2koe.pilot import LANGUAGES, digest, measure, run, validate

PILOT = Path(__file__).resolve().parents[1] / "experiments/m1_voice_identity/pilot.json"


class TestPilot(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name) / "test"
        self.config = json.loads(PILOT.read_text(encoding="utf-8"))
        self.calls = []

        class FakeVoice:
            device = "test"
            dtype = "float32"
            rate = 48000

            def generate(_, text, seed, reference):
                self.calls.append((text, seed, reference))
                return 1.2 * np.sin(np.arange(48000) * 0.04)

        self.factory = lambda *_: FakeVoice()

    def phase(self, phase):
        with redirect_stdout(io.StringIO()):
            run(phase, self.config, self.out, "cpu", True, factory=self.factory)

    def test_design_and_reload(self):
        self.phase("design")
        self.phase("render")
        ref = self.out / "reference.wav"
        self.assertEqual(self.calls[0], (
            f'({self.config["voice_design"]}){self.config["reference_text"]}',
            self.config["seed"], None,
        ))
        self.assertEqual(self.calls[1:], [
            (self.config["lines"][lang], self.config["seed"] + i, ref)
            for i, lang in enumerate(LANGUAGES, 1)
        ])
        report = json.loads((self.out / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(report["reference_sha256"], digest(ref))
        self.assertEqual(set(report["clips"]), set(LANGUAGES))
        for label, row in report["clips"].items():
            wav = self.out / (label + ".wav")
            self.assertEqual(digest(wav), row["sha256"])
            self.assertEqual(sf.info(wav).subtype, "PCM_24")
            self.assertLess(row["peak"], 1)
            self.assertEqual(row["seconds"], 1)

    def test_variants(self):
        variants = json.loads(PILOT.with_name("variants.json").read_text(encoding="utf-8"))
        for name, settings in variants.items():
            lang, seed, text = prompt(self.config, name, settings)
            self.assertIn(lang, LANGUAGES)
            self.assertIsInstance(seed, int)
            self.assertTrue(text.endswith(settings[3] if len(settings) == 4 else self.config["lines"][lang]))
        with self.assertRaises(ValueError):
            prompt(self.config, "../th2", variants["th2"])

    def test_wrong_languages_or_blank_prompt(self):
        for lines in ({"en": "Hi"}, {**self.config["lines"], "ja": "  "}):
            with self.assertRaises(ValueError):
                validate({**self.config, "lines": lines})

    def test_corrupt_reference(self):
        self.phase("design")
        (self.out / "reference.wav").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.phase("render")
        self.assertEqual(len(self.calls), 1)

    def test_configuration_change(self):
        self.phase("design")
        self.config["seed"] += 1
        with self.assertRaisesRegex(ValueError, "changed"):
            self.phase("render")

    def test_verify_tampering(self):
        self.phase("design")
        self.phase("render")
        self.assertEqual(set(verify(self.out)), {"reference", *LANGUAGES})
        (self.out / "ja.wav").write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError, "file changed"):
            verify(self.out)

    def test_no_overwrite(self):
        self.phase("design")
        with self.assertRaises(FileExistsError):
            self.phase("design")
        self.phase("render")
        with self.assertRaises(FileExistsError):
            self.phase("render")

    def test_reject_bad_audio(self):
        for samples, rate in [
            (np.zeros(48000), 48000), (np.ones((48000, 2)), 48000),
            (np.full(48000, np.nan), 48000), (np.ones(48000), 16000),
            (np.ones(15), 48000), (np.ones(48000 * 21), 48000),
        ]:
            with self.assertRaises(ValueError):
                measure(samples, rate)
