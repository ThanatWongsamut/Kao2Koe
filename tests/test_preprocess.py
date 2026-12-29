import copy
from datetime import date
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if find_spec("PIL"):
    from PIL import Image
    from experiments.m2_2_preprocessing.fixtures import make
    from kao2koe.preprocess import (
        BACKGROUND, PANELS, ROLES, check_source, grid_boxes, prepare_view, regions, run,
    )


@unittest.skipUnless(find_spec("PIL"), "install the portraits extra")
class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.manifest = make(self.base / "inputs")
        self.spec = json.loads(self.manifest.read_text())
        self.rows = self.spec["characters"]
        self.out = self.base / "out"

    def process(self):
        self.manifest.write_text(json.dumps(self.spec))
        run(self.manifest, self.out)
        return json.loads((self.out / "manifest.json").read_text())["characters"]

    def test_end_to_end(self):
        before = {p: p.read_bytes() for p in self.manifest.parent.glob("*.png")}
        portrait, grid, partial, both = self.process()
        self.assertEqual(portrait["view_mask"], [True] + [False]*6)
        self.assertEqual(portrait["selections"]["combined"], [])
        self.assertEqual(grid["selections"]["sheet"], list(PANELS))
        self.assertEqual(grid["views"]["expression_3"]["source_box"], [642, 308, 942, 584])
        self.assertEqual(partial["view_mask"], [False, True, False, False, False, True, False])
        self.assertEqual(both["selections"]["combined"], list(ROLES[:6]))
        self.assertEqual(both["combined_overflow"], ["expression_3"])
        self.assertEqual(both["selections"]["sheet"], list(PANELS))
        self.assertEqual(len(list(self.out.rglob("*.png"))), 16)
        for row in (portrait, grid, partial, both):
            for view in row["views"].values():
                path = self.out / view["path"]
                self.assertEqual(view["sha256"], sha256(path.read_bytes()).hexdigest())
                with Image.open(path) as im:
                    self.assertEqual((im.mode, im.size), ("RGB", (512, 512)))
                    self.assertFalse(im.info)
                    self.assertEqual(im.getpixel((0, 0)), BACKGROUND)
                    self.assertFalse(any(color == (255, 0, 255) for _, color in im.getcolors(512**2)))
        self.assertTrue(all(p.read_bytes() == data for p, data in before.items()))

    def test_repeatable_and_non_overwriting(self):
        self.process()
        with self.assertRaisesRegex(ValueError, "new output"):
            run(self.manifest, self.out)
        second = self.base / "replay"
        run(self.manifest, second)
        for p in self.out.rglob("*"):
            if p.is_file():
                self.assertEqual(p.read_bytes(), (second / p.relative_to(self.out)).read_bytes())

    def test_missing_grid_view_and_rounding(self):
        grid = {"columns": 3, "roles": ["neutral_face", None, "expression_1"]}
        self.assertEqual(grid_boxes(grid, (101, 90)), {
            "neutral_face": [0, 0, 33, 90], "expression_1": [67, 0, 101, 90]})
        self.rows[-1]["sheet"]["grid"]["roles"] = [None] + list(PANELS[1:])
        both = self.process()[-1]
        self.assertEqual(both["selections"]["combined"], ["original", *PANELS[1:]])
        self.assertFalse(both["combined_overflow"])

    def test_orientation_and_explicit_portrait_box(self):
        image = Image.new("RGB", (100, 60), "red")
        image.paste("blue", (50, 0, 100, 60))
        exif = Image.Exif()
        exif[274], exif[315] = 6, "private"
        path = self.manifest.parent / "example.jpg"
        image.save(path, exif=exif)
        self.rows[0]["portrait"].update(path=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                                        box=[0, 10, 60, 90])
        row = self.process()[0]
        self.assertEqual(row["sources"]["portrait"]["oriented_size"], [60, 100])
        self.assertEqual(row["views"]["original"]["content_box"], [64, 0, 448, 512])
        with Image.open(self.out / row["views"]["original"]["path"]) as result:
            self.assertFalse(result.getexif())
            self.assertGreater(result.getpixel((256, 50))[0], 240)
            self.assertGreater(result.getpixel((256, 460))[2], 240)

    def test_reject_invalid_layouts(self):
        for layout in [
            {"grid": {"columns": 0, "roles": [None]}},
            {"grid": {"columns": 2, "roles": ["upper_body"]}},
            {"grid": {"columns": 2, "roles": ["upper_body"]*2}},
            {"grid": {"columns": 1, "roles": [None]}},
            {"grid": {"columns": 1, "roles": ["upper_body"], "margin": [0, 99]}},
            {"boxes": {"upper_body": [0, 0, 101, 50]}},
            {"boxes": {"upper_body": [0, False, 5, 6]}},
            {"boxes": {"upper_body": [0, 0, 50, 50], "neutral_face": [49, 49, 100, 100]}},
            {"boxes": {"original": [0, 0, 50, 50]}},
            {"grid": {}, "boxes": {}},
        ]:
            with self.subTest(layout=layout), self.assertRaises(ValueError):
                regions("sheet", layout, (100, 100))

    def test_held_sources_fail_before_file_access(self):
        self.rows[0]["portrait"]["path"] = "does-not-exist"
        self.rows[-1]["sheet"]["rights"]["h3_derived"] = True
        with self.assertRaisesRegex(ValueError, "H3"):
            self.process()
        self.spec["schema"] = "kao2koe.m2.1.v1"
        with self.assertRaisesRegex(ValueError, "M2.2"):
            self.process()
        self.assertFalse(self.out.exists())

    def test_development_permissions(self):
        asset = self.rows[0]["portrait"]
        today = date(2026, 12, 29)
        with self.assertRaises(ValueError):
            check_source(asset, "development", today)
        asset["rights"].update(origin="licensed", preprocessing="approved", valid_through="2026-12-29")
        check_source(asset, "development", today)
        for k, v in [("origin", "unknown"), ("valid_through", "2026-12-28"),
                     ("preprocessing", "hold"), ("h3_derived", None)]:
            bad = copy.deepcopy(asset)
            bad["rights"][k] = v
            with self.subTest(field=k), self.assertRaises(ValueError):
                check_source(bad, "development", today)

    def test_failure_leaves_no_partial_batch(self):
        sheet = self.rows[-1]["sheet"]
        for change, message in [({"sha256": "0"*64}, "checksum"), ({"path": "../escape"}, "unsafe")]:
            original = sheet.copy()
            sheet.update(change)
            with self.assertRaisesRegex(ValueError, message):
                self.process()
            self.assertFalse(self.out.exists())
            sheet.update(original)

    def test_blank_and_repeated_views(self):
        with self.assertRaisesRegex(ValueError, "blank"):
            prepare_view(Image.new("RGBA", (64, 64)), [0, 0, 64, 64])
        target = self.manifest.parent / "grid_s.png"
        with Image.open(target) as sheet:
            sheet.paste(sheet.crop((18, 16, 318, 292)), (330, 16))
            sheet.save(target)
        self.rows[1]["sheet"]["sha256"] = sha256(target.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "repeated view"):
            self.process()
        self.assertFalse(self.out.exists())

    def test_duplicate_keys_and_ids(self):
        self.manifest.write_text('{"schema":1,"schema":2}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            run(self.manifest, self.out)
        self.rows[1]["character_id"] = self.rows[0]["character_id"].upper()
        with self.assertRaisesRegex(ValueError, "duplicate character"):
            self.process()

    def test_development_batch_does_not_export_notes(self):
        self.rows[1:] = []
        row = self.rows[0]
        row.update(split="development", creator_notes="PRIVATE_NOTE")
        row["portrait"]["rights"].update(origin="creator_original", preprocessing="approved",
                                         id="review_1", valid_through="9999-12-31")
        result = self.process()[0]
        self.assertEqual(result["sources"]["portrait"]["rights_id"], "review_1")
        self.assertNotIn("PRIVATE_NOTE", json.dumps(result))
        self.assertNotIn("portrait_p.png", json.dumps(result))

    def test_webp_and_multiframe_rejection(self):
        from PIL import features
        if not features.check("webp"):
            self.skipTest("WebP support unavailable")
        self.rows[1:] = []
        with Image.open(self.manifest.parent / "portrait_p.png") as im:
            path = self.manifest.parent / "example.webp"
            im.save(path, lossless=True)
            self.rows[0]["portrait"].update(path=path.name, sha256=sha256(path.read_bytes()).hexdigest())
            self.process()
            self.out = self.base / "animated"
            im.save(path, save_all=True, append_images=[im.rotate(180)], duration=500)
            self.rows[0]["portrait"]["sha256"] = sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "single image"):
                self.process()
