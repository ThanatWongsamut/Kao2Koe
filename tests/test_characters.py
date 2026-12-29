import itertools
import json
import tempfile
import unittest
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

from kao2koe.characters import DOMAINS, LANGUAGES, SCHEMA, SOURCE, USES, audit, check_manifest


def fixture():
    rows = []
    for i, (domain, lang, _) in enumerate(itertools.product(DOMAINS, LANGUAGES, range(4))):
        cid = f"K{i:02}"
        rows.append(dict(character_id=cid, family_id=f"fam_{cid}", domain=domain,
                         audition_language=lang, view="original", path=f"images/{cid}.png",
                         source_id=str(i), rights_id="group", prompt=f"test {i}", size=[512, 512],
                         split="development", sha256=sha256(cid.encode()).hexdigest()))
    return dict(schema=SCHEMA, characters=rows, rights=dict(
        id="group", generator=SOURCE, generator_version="test", input_assets=[],
        source_kind="synthetic_text_only", h3_derived=False, status="pending",
        approved_at=None, uses=dict.fromkeys(USES, "hold"), terms=["test"],
        review_before="before use", retention="test only"))


class TestCollection(unittest.TestCase):
    def test_slots(self):
        counts = check_manifest(fixture())
        self.assertEqual(counts["anime"], {"th": 4, "en": 4, "ja": 4})
        self.assertEqual(counts["realistic"], counts["anime"])

    def test_mixed_or_missing_rights(self):
        for key, value in [("generator", "unknown"), ("h3_derived", True),
                           ("input_assets", ["sheet"]), ("uses", {}),
                           ("status", "approved"), ("terms", [])]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                data = fixture()
                data["rights"][key] = value
                check_manifest(data)
        data = fixture()
        data["rights"]["uses"]["training"] = "approved"
        with self.assertRaises(ValueError):
            check_manifest(data)

    def test_invalid_assignment(self):
        for key, value in [("audition_language", "ja"), ("domain", "realistic"),
                           ("split", "train"), ("rights_id", "other"),
                           ("path", "../K00.png"), ("view", "generated_sheet")]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                data = fixture()
                data["characters"][0][key] = value
                check_manifest(data)

    def test_repeats(self):
        for field in ("character_id", "sha256", "family_id", "source_id", "prompt"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "duplicate"):
                data = fixture()
                rows = data["characters"]
                rows[0][field] = rows[1][field]
                check_manifest(data)

    @unittest.skipUnless(find_spec("PIL"), "install the portraits extra for image I/O")
    def test_private_folder(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "images").mkdir()
            data = fixture()
            manifest = root / "manifest.json"
            for i, row in enumerate(data["characters"]):
                path = root / row["path"]
                Image.new("RGB", (512, 512), (i, 0, 0)).save(path)
                row["sha256"] = sha256(path.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(data))
            self.assertEqual(audit(root)["pairs_checked"], 276)
            Image.new("RGB", (512, 512), (0, 0, 0)).save(path, compress_level=1)
            with self.assertRaisesRegex(ValueError, "changed"):
                audit(root)
            row["sha256"] = sha256(path.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "identical decoded"):
                audit(root)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "inventory"):
                audit(root)
