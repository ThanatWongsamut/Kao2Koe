"""Reproduce M1.6 from the public evidence, without checkpoints or recordings."""
import unittest
from collections import Counter
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path

from kao2koe.benchmark import write_table
from kao2koe.encoders import read_table
from kao2koe.robustness import ALTERNATIVES, SPEC, VOICES, read_json, variant_jobs
from kao2koe.robustness_results import identity
from kao2koe.selection import (ROOT, SEEDS, FORMS, candidate, priority, read_candidates,
                                 reports, select, validate)


class Selection(unittest.TestCase):
    def test_grid(self):
        config = read_json(ALTERNATIVES)
        jobs = list(variant_jobs(config))
        self.assertEqual(len(jobs), 432)
        self.assertEqual(len(set(j["clip"] for j in jobs)), 432)
        self.assertEqual(Counter(j["voice"] for j in jobs), dict.fromkeys(VOICES, 36))
        self.assertTrue(all(j["canonical"] != j["text"] for j in jobs))
        for key in ("seeds", "variants"):
            broken = deepcopy(config)
            broken[key].pop()
            with self.assertRaises(ValueError):
                list(variant_jobs(broken))

    def test_decision_without_audit_fields(self):
        pool = [dict(form=f, seed=s, medium_edits=1, ecapa_rank=1, ecapa_margin=0.1)
                for f in FORMS for s in SEEDS]
        pool[1].update(medium_edits=0, ecapa_rank=2, ecapa_margin=-0.01)
        pool[2].update(medium_edits=2, ecapa_margin=0.9)
        pool[4].update(medium_edits=0)
        choices = {k: (r, n) for k, r, n in select(pool)}
        self.assertEqual(choices["three"], (pool[0], 3))
        self.assertEqual(choices["speaker"], (pool[2], 3))
        self.assertEqual(choices["adaptive"], (pool[4], 9))
        pool[0]["medium_edits"] = 0
        self.assertEqual(list(select(pool))[-1], ("adaptive", pool[0], 3))
        self.assertEqual(min(reversed(pool), key=priority), pool[0])
        pool[4].update(small_match=1, wavlm_rank=1, ecapa_margin=0.5)
        self.assertEqual(list(select(pool))[-1], ("adaptive", pool[0], 3))
        self.assertEqual(list(select(pool))[-2], ("nine", pool[4], 9))

    def test_public_evidence(self):
        rows = read_candidates(ROOT / "candidates.csv")
        self.assertEqual(len(rows), 972)
        self.assertEqual(len({r["sha256"] for r in rows}), len(rows))
        for a, b in zip(rows[:540], read_table(SPEC.with_name("trials.csv")), strict=True):
            self.assertEqual(a, candidate(b, dict(sha256=b["sha256"], transcript=a["small"])))
        for m in ("ecapa", "wavlm"):
            for r, scores in zip(rows[540:], read_table(ROOT / (m + ".csv")), strict=True):
                self.assertEqual((r["clip"], r["sha256"]), (scores["clip"], scores["sha256"]))
                values = {v: float(scores[v]) for v in VOICES}
                self.assertTrue(all(-1 <= v <= 1 for v in values.values()))
                result = identity(values, r["voice"], m)
                for field in ("_rank", "_margin"):
                    self.assertEqual(result[m+field+"12"], r[m+field])
        with TemporaryDirectory() as folder:
            for name, table in reports(rows).items():
                path = Path(folder) / (name + ".csv")
                write_table(path, table)
                self.assertEqual(path.read_bytes(), (ROOT / path.name).read_bytes())
        with self.assertRaises(ValueError):
            validate(rows[1:])
        rows[-1]["canonical"] = rows[-1]["text"]
        with self.assertRaises(ValueError):
            validate(rows)

    def test_listening_pairs(self):
        review = read_table(ROOT / "listening.csv")
        self.assertEqual(Counter(r["group"] for r in review), {"form": 12, "selection": 24})
        records = {r["clip"]: r for r in read_candidates(ROOT / "candidates.csv")}
        policies = {(r["voice"], r["target"], r["line"], r["policy"]): r["clip"]
                    for r in read_table(ROOT / "choices.csv")}
        outcomes = Counter()
        for r in review:
            clips = [r[k] for k in ("first", "second", "third") if r[k]]
            self.assertIn(r["clearer"], [*clips, "tie"])
            keys = {(records[c]["voice"], records[c]["target"], records[c]["line"]) for c in clips}
            self.assertEqual(len(keys), 1)
            if r["group"] == "form":
                self.assertEqual({records[c]["form"] for c in clips}, set(FORMS))
                self.assertEqual(len({records[c]["seed"] for c in clips}), 1)
            else:
                key = keys.pop()
                baseline, selected = policies[key + ("42",)], policies[key + ("adaptive",)]
                self.assertCountEqual(clips, [baseline, selected])
                if selected == baseline:
                    outcomes["same"] += 1
                elif r["clearer"] == "tie":
                    outcomes["tie"] += 1
                else:
                    outcomes["adaptive" if r["clearer"] == selected else "baseline"] += 1
        self.assertEqual(outcomes, {"adaptive": 11, "baseline": 1, "same": 5, "tie": 7})
