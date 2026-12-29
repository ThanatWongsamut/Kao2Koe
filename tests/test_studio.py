"""Local casting and reference reuse without downloading models."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from kao2koe.benchmark import DESIGN, VOICES, read_json, save_json
from kao2koe.pilot import digest
from kao2koe.studio import DIRECTIONS, Studio


class Synth:
    rate = 48000

    def __init__(self):
        self.refs = []

    def generate(self, text, seed, reference):
        self.refs.append(reference.read_bytes())
        return np.sin(np.arange(48000) * .05) * .2


class TestStudio(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.bank, self.store = root / "bank", root / "voices"
        (self.bank / "en1").mkdir(parents=True)
        save_json(self.bank / "design.json", read_json(DESIGN))
        self.info = {}
        for key, tag in [("en1", "reference"), ("en1_th", "th")]:
            path = self.bank / "en1" / (tag + ".wav")
            path.write_bytes(key.encode("ascii"))
            self.info[key] = dict(file=path.name, sha256=digest(path), seed=123)
        fake = patch("kao2koe.studio.collect", return_value=({}, self.info))
        fake.start()
        self.addCleanup(fake.stop)
        self.renderer = Synth()
        self.studio = Studio(self.bank, self.store, renderer=self.renderer,
                             ranker=lambda images: list(range(len(VOICES))))

    @patch("kao2koe.studio._image", side_effect=lambda x: x)
    def test_inputs(self, convert):
        self.assertEqual(set(DIRECTIONS), set(VOICES))
        for args in [("portrait",), (None, "sheet"), ("portrait", "sheet")]:
            self.assertEqual(self.studio.cast(*args), list(reversed(VOICES))[:3])
        self.assertEqual(convert.call_count, 4)
        with self.assertRaises(ValueError):
            self.studio.cast(None)
        self.assertEqual(self.studio.audition("en1", "th").read_bytes(), b"en1_th")

    def test_reload_and_reuse(self):
        key = self.studio.save("en1", "Aki")
        other = Studio(self.bank, self.store, renderer=self.renderer)
        self.assertEqual(other.identities(), {key: "Aki"})
        for lang, text in [("en", "Hello"), ("th", "สวัสดี"), ("ja", "こんにちは")]:
            out = other.speak(key, lang, text)
            row = read_json(out.with_suffix(".json"))
            self.assertEqual(row["sha256"], digest(out))
            self.assertEqual(row["reference_sha256"], self.info["en1"]["sha256"])
            self.assertEqual(row["text"], text)
        self.assertEqual(self.renderer.refs, [b"en1"] * 3)
        (self.store / key / "reference.wav").write_bytes(b"oops")
        with self.assertRaises(ValueError):
            other.speak(key, "en", "Hello")

    def test_reject_invalid_inputs(self):
        for v in ("../", "en123", ""):
            with self.assertRaises(ValueError):
                self.studio.save(v, "test")
        key = self.studio.save("en1", "Test")
        for args in [(key, "en", " ", 0), (key, "en", "x"*121, 0), (key, "fr", "a", 0),
                     (key, "th", "a", -1), ("../", "en", "hi", 42)]:
            with self.assertRaises(ValueError):
                self.studio.speak(*args)
        (self.bank / "en1/reference.wav").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.studio.save("en1", "changed")
