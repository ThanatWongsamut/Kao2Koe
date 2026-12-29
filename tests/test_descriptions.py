from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if find_spec("PIL"):
    from experiments.m2_2_preprocessing.fixtures import make
    from kao2koe import descriptions as desc, features, preprocess, siglip


@unittest.skipUnless(find_spec("PIL"), "install the portraits or vision extra")
class DescriptionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.inputs = make(self.base / "source")
        self.views = self.base / "views"
        self.cache = self.base / "cache"
        self.bank, digest = features.document(desc.BANK)
        self.phrases = self.base / "phrases.npz"
        self.out = self.base / "designs.json"
        self.vectors = np.eye(len(self.bank["directions"]), siglip.WIDTH, dtype=np.float32)
        np.savez(self.phrases, vectors=np.repeat(self.vectors, 2, axis=0),
                 bank_sha256=digest, revision=siglip.REVISION)

    def prepare(self):
        preprocess.run(self.inputs, self.views)
        with patch.object(features, "Encoder") as factory:
            encoder = factory.return_value
            encoder.metadata = dict(model=siglip.MODEL, revision=siglip.REVISION, width=siglip.WIDTH,
                                    pooling="pooler_output", files=siglip.FILES)
            encoder.side_effect = lambda images: np.stack([self.vectors[1]] * len(images))
            features.run(self.inputs, self.views, self.base, self.cache)

    def run_case(self):
        return desc.run(self.inputs, self.views, self.cache, self.phrases, self.out)

    def test_conditions_and_format(self):
        self.prepare()
        result = self.run_case()
        self.assertEqual(len(result["cases"]), 6)
        self.assertEqual(result["scope"], "descriptions_only")
        self.assertEqual(result["cases"][-1]["rows"], [9, 10, 11, 12, 13, 14])
        for case in result["cases"]:
            self.assertEqual(len(case["scores"]), 12)
            self.assertEqual(len(case["choices"]), 3)
            self.assertEqual({d["register"] for d in case["choices"]}, set(desc.REGISTERS))
            for choice in case["choices"]:
                self.assertEqual(set(choice["prompts"]), {"th", "en", "ja"})
                for lang, prompt in choice["prompts"].items():
                    self.assertTrue(prompt.startswith("(" + choice["voice"]))
                    self.assertEqual(prompt.count("("), 1)
                    self.assertEqual(prompt.count(")"), 1)
                    self.assertEqual(prompt.split(")")[1], self.bank["lines"][lang])
        with self.assertRaisesRegex(ValueError, "new output"):
            self.run_case()

    def test_pixels_drive_selection_and_views_have_equal_weight(self):
        cues = np.repeat(self.vectors[:, None, :], 2, axis=1)
        first, _ = desc.rank(self.vectors[[0]], cues, self.bank)
        second, _ = desc.rank(self.vectors[[1]], cues, self.bank)
        self.assertNotEqual(first[0]["id"], second[0]["id"])
        _, scores = desc.rank(self.vectors[[0, 1]], cues, self.bank)
        self.assertEqual(scores[first[0]["id"]], .5)
        self.assertEqual(scores[second[0]["id"]], .5)

    def test_invalid_prompts(self):
        self.bank["lines"]["en"] = "(another instruction)hello"
        with self.assertRaisesRegex(ValueError, "prompt"):
            desc.validate_bank(self.bank)

    def test_changed_matrix_and_selection(self):
        self.prepare()
        path = self.cache / "unit.npy"
        data = path.read_bytes()
        path.write_bytes(data + b"bad")
        with self.assertRaisesRegex(ValueError, "matrix"):
            self.run_case()
        path.write_bytes(data)
        path = self.cache / "manifest.json"
        meta, _ = features.document(path)
        meta["characters"][0]["selections"]["portrait"] = [3]
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "selection"):
            self.run_case()
        self.assertFalse(self.out.exists())

    def test_stale_or_invalid_phrase_cache(self):
        with self.assertRaisesRegex(ValueError, "unit vectors"):
            desc.unit_matrix(self.vectors * np.nan, len(self.vectors))
        bank = self.base / "modified.json"
        bank.write_bytes(desc.BANK.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "stale"):
            desc.read_bank(bank, self.phrases)

    def test_grants_bound_to_feature_cache_and_selected_assets(self):
        plan = {"split": "development", "rows": [{"asset_id": "a"}, {"asset_id": "b"}]}
        grant = dict(voice_description="approved", h3_derived=False, valid_through="9999-12-31")
        path = self.base / "review.json"
        with self.assertRaisesRegex(ValueError, "separate"):
            desc.check_review(plan, "digest", None)
        for key, bad in [("h3_derived", True), ("h3_derived", None),
                         ("voice_description", "hold"), ("valid_through", "2000-01-01")]:
            assets = {"a": grant, "b": {**grant, key: bad}}
            path.write_text(json.dumps(dict(assets=assets, features_sha256="digest")))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "grant"):
                desc.check_review(plan, "digest", path)
        path.write_text(json.dumps(dict(assets={"a": grant, "b": grant}, features_sha256="digest")))
        with self.assertRaisesRegex(ValueError, "review"):
            desc.check_review(plan, "changed", path)
        self.assertEqual(desc.check_review(plan, "digest", path), sha256(path.read_bytes()).hexdigest())
