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
    from kao2koe import features, preprocess, siglip


@unittest.skipUnless(find_spec("PIL"), "install the portraits or vision extra")
class FeatureTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.inputs = make(self.base / "inputs")
        self.views = self.base / "views"
        self.manifest = self.views / "manifest.json"
        self.out = self.base / "output"
        preprocess.run(self.inputs, self.views)
        mock = patch.object(features, "Encoder")
        self.encoder = mock.start()
        self.addCleanup(mock.stop)
        self.encoder.return_value.metadata = {"model": "test"}
        self.encoder.return_value.side_effect = lambda images: np.tile(
            np.arange(768, dtype=np.float32), (len(images), 1))

    def extract(self, **kwargs):
        return features.run(self.inputs, self.views, self.base / "weights", self.out, **kwargs)

    def test_all_conditions_reuse_row_indices(self):
        data = self.extract(batch_size=3)
        self.assertEqual(len(data["rows"]), 16)
        self.assertEqual(self.encoder.return_value.call_count, 6)
        both = data["characters"][-1]
        self.assertEqual(both["selections"], {
            "portrait": [9], "sheet": [10, 11, 12, 13, 14, 15],
            "combined": [9, 10, 11, 12, 13, 14]})
        self.assertEqual(data["characters"][2]["selections"], {"sheet": [7, 8]})
        for name, record in data["arrays"].items():
            path = self.out / record["path"]
            self.assertEqual(record["sha256"], sha256(path.read_bytes()).hexdigest())
            arr = np.load(path, allow_pickle=False)
            self.assertEqual(arr.shape, (16, 768))
            self.assertEqual(arr.dtype, np.float32)
            if name == "unit":
                np.testing.assert_allclose(np.linalg.norm(arr, axis=1), 1, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "new output"):
            self.extract()

    def test_combined_excludes_unselected_files(self):
        (self.views / "both/expression_3.png").unlink()
        (self.views / "portrait/original.png").unlink()
        data = self.extract(condition="combined")
        self.assertEqual(len(data["rows"]), 6)
        self.assertEqual(data["skipped"], ["portrait", "grid", "partial"])
        row, = data["characters"]
        self.assertEqual(row["available_mask"], [True] * 7)
        self.assertEqual(row["encoded_mask"], [True] * 6 + [False])

    def test_changed_manifest_or_views_fail(self):
        data = json.loads(self.manifest.read_text())
        for key, value in [("view_mask", [False]*7), ("selections", {}), ("family_id", "other")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                changed = json.loads(json.dumps(data))
                changed["characters"][0][key] = value
                self.manifest.write_text(json.dumps(changed))
                self.extract()
        data["characters"][0]["views"]["original"]["path"] = "../bad.png"
        self.manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "lineage"):
            self.extract()
        self.encoder.assert_not_called()

    def test_input_binding_and_corrupt_pixels(self):
        raw = self.inputs.read_bytes()
        self.inputs.write_bytes(raw + b" ")
        with self.assertRaisesRegex(ValueError, "linked"):
            self.extract()
        self.encoder.assert_not_called()
        self.inputs.write_bytes(raw)
        (self.views / "both/expression_3.png").write_bytes(b"bad data")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.extract()
        self.assertFalse(self.out.exists())

    def development(self):
        # Only mock the declarations and encoder, using generated project test patterns.
        spec = json.loads(self.inputs.read_text())
        row = spec["characters"][-1]
        spec["characters"] = [row]
        row["split"] = "development"
        approvals = {}
        for kind in ("portrait", "sheet"):
            source = row[kind]
            source["rights"].update(origin="licensed", preprocessing="approved",
                                    valid_through="9999-12-31")
            approvals[source["asset_id"]] = dict(rights_id="geometry", source_sha256=source["sha256"],
                h3_derived=False, feature_extraction="approved", valid_through="9999-12-31")
        self.inputs.write_text(json.dumps(spec))
        self.views = self.base / "dev"
        preprocess.run(self.inputs, self.views)
        digest = sha256((self.views / "manifest.json").read_bytes()).hexdigest()
        return {"views_sha256": digest, "assets": approvals}

    def test_feature_grants_are_separate_and_scoped(self):
        review = self.development()
        with self.assertRaisesRegex(ValueError, "separate feature"):
            self.extract()
        path = self.base / "rights.json"
        review["assets"].pop("both_s")
        path.write_text(json.dumps(review))
        with self.assertRaisesRegex(ValueError, "both_s"):
            self.extract(rights=path)
        self.encoder.assert_not_called()
        data = self.extract(condition="portrait", rights=path)
        self.assertEqual(len(data["rows"]), 1)
        self.assertEqual(data["review_sha256"], sha256(path.read_bytes()).hexdigest())

    def test_stale_review_unknown_origin_or_held(self):
        review = self.development()
        path = self.base / "rights.json"
        for key, value in [("source_sha256", "0"*64), ("valid_through", "2000-01-01"),
                           ("feature_extraction", "hold"), ("h3_derived", None),
                           ("h3_derived", True), ("rights_id", "other")]:
            bad = json.loads(json.dumps(review))
            bad["assets"]["both_s"][key] = value
            path.write_text(json.dumps(bad))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "approval"):
                self.extract(rights=path)
        review["views_sha256"] = "0"*64
        path.write_text(json.dumps(review))
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.extract(rights=path)
        self.encoder.assert_not_called()

    def test_invalid_encoder_outputs(self):
        for width, value in [(767, 1), (768, 0), (768, np.nan), (768, np.inf)]:
            self.encoder.return_value.side_effect = lambda images: np.full(
                (len(images), width), value, dtype=np.float32)
            with self.subTest(width=width, value=value), self.assertRaises(ValueError):
                self.extract()
            self.assertFalse(self.out.exists())

    def test_unpinned_model_rejected(self):
        with self.assertRaisesRegex(ValueError, "index"):
            siglip.vision_header(b"wrong header")
        (self.base / "config.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "digest"):
            siglip.verify(self.base)
