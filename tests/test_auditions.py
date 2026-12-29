import copy
from datetime import date, timedelta
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("PIL"):
    from kao2koe import auditions as a
    from kao2koe.descriptions import prompts, BANK


@unittest.skipUnless(find_spec("PIL"), "install the portraits extra")
class AuditionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.report = self.base / "descriptions.json"
        self.review = self.base / "approval.json"
        bank, bank_sha = a.document(BANK)
        choices = [dict(**d, prompts=prompts(d["voice"], bank["lines"]))
                   for d in bank["directions"][::4]]
        cases, grants = [], {}
        for i in range(24):
            cid = f"demo{i:02}"
            cases.append(dict(character_id=cid, choices=copy.deepcopy(choices),
                              condition="portrait", roles=["original"]))
            grants[cid] = dict(language=("th", "en", "ja")[i % 3],
                               domain="anime" if i < 12 else "realistic", h3_derived=False,
                               valid_through="9999-12-31", rights_id="demo", voice_audition="approved")
        self.data = dict(schema=a.SCHEMA, split="development", review_sha256="test",
                         scope="descriptions_only", cases=cases, lines=bank["lines"],
                         bank_sha256=bank_sha, voxcpm2=a.VOX)
        self.grants = grants

    def generate(self):
        self.report.write_text(json.dumps(self.data))
        self.review.write_text(json.dumps(dict(descriptions_sha256=a.digest(self.report),
                                               characters=self.grants)))
        return a.plan(self.report, self.review)["jobs"]

    def test_complete_schedule(self):
        jobs = self.generate()
        self.assertEqual(len(jobs), 216)
        self.assertEqual(len({r["clip"] for r in jobs}), 216)
        self.assertEqual(len({r["seed"] for r in jobs}), 216)
        self.assertEqual(jobs, self.generate())
        for i in range(0, len(jobs), 9):
            group = jobs[i:i+9]
            self.assertEqual(len({j["prompt"] for j in group}), 3)
            self.assertEqual(len({j["line"] for j in group}), 1)
            self.assertTrue(all(j["prompt"].endswith(")" + j["line"]) for j in group))

    def test_guidance_changes_only_design(self):
        baseline = self.generate()
        grant = json.loads(self.review.read_text())
        targets = {cid: ("F", "M", "open")[i % 3] for i, cid in enumerate(self.grants)}
        grant["presentation"] = targets
        self.review.write_text(json.dumps(grant))
        guided = a.plan(self.report, self.review)
        self.assertEqual(guided["schema"], "kao2koe.m2.7.jobs.v1")
        for old, new in zip(baseline, guided["jobs"], strict=True):
            target = targets[old["character"]]
            expected = {"F": "An adult woman. ", "M": "An adult man. ", "open": ""}[target]
            self.assertEqual(new, {**old, "prompt": "(" + expected + old["prompt"][1:]})
        for bad in (None, {}, {**targets, "demo00": "m)"}, {**targets, "unknown": "F"}):
            grant["presentation"] = bad
            self.review.write_text(json.dumps(grant))
            with self.assertRaises(ValueError):
                a.plan(self.report, self.review)

    def test_held_or_incomplete(self):
        for key, value in [("h3_derived", True), ("h3_derived", None),
                           ("voice_audition", "hold"),
                           ("valid_through", str(date.today() - timedelta(days=2))),
                           ("language", "ja"), ("domain", "realistic")]:
            record = self.grants["demo00"]
            previous = record[key]
            record[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.generate()
            record[key] = previous
        del self.grants["demo00"]
        with self.assertRaises(ValueError):
            self.generate()

    def test_bound_prompt_and_condition(self):
        self.generate()
        self.report.write_text(self.report.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "review"):
            a.plan(self.report, self.review)
        case = self.data["cases"][1]
        case["condition"] = "sheet"
        with self.assertRaisesRegex(ValueError, "portrait"):
            self.generate()
        case["condition"] = "portrait"
        case["choices"][0]["prompts"]["en"] = "(new voice)Other script"
        with self.assertRaisesRegex(ValueError, "prompt"):
            self.generate()

    def grid(self):
        rows = [dict(clip=f"{rank}-{take}", rank=rank, take=take, character="D", line="test",
                     technical_flag=False, medium_edits=0)
                for rank in (1, 2, 3) for take in (1, 2, 3)]
        return rows, {r["clip"]: np.eye(9)[i] for i, r in enumerate(rows)}

    def test_quality_before_diversity(self):
        rows, vectors = self.grid()
        rows[0]["technical_flag"] = True
        rows[1]["medium_edits"] = 1
        vectors["2-1"] = vectors["1-3"]
        picked, pairs = a.pick(rows, vectors)
        self.assertEqual(picked, ["1-3", "2-2", "3-1"])
        self.assertEqual(pairs, [0, 0, 0])
        for row in rows:
            row["small_edits"] = 99 if row["clip"] in picked else 0
        self.assertEqual(a.pick(rows[::-1], vectors)[0], picked)

    def test_bad_panel_rejected(self):
        rows, vectors = self.grid()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            a.pick(rows[:-1], vectors)
        rows[-1]["line"] = "different"
        with self.assertRaisesRegex(ValueError, "panel"):
            a.pick(rows, vectors)

    def test_script_metric(self):
        self.assertEqual(a.edits(dict(language="ja", line="鍵はドアのそば。"), "かぎはどあの側"), 0)
        self.assertGreater(a.edits(dict(language="th", line="วางกุญแจ"), "วาง"), 0)

    def test_optional_silence_indicator(self):
        normal = dict(seconds=2.88, at_cap=False)
        self.assertFalse(a.technical_flag(normal, "th", "th"))
        self.assertTrue(a.technical_flag(normal, "km", "th"))
        for flag in [dict(near_silent=True), dict(at_cap=True), dict(seconds=6.56)]:
            self.assertTrue(a.technical_flag({**normal, **flag}, "th", "th"))
