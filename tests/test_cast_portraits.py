import unittest
from importlib.util import find_spec
import numpy as np

from experiments.m3_4_cast import design as d, selection as sel, bundle
from experiments.m3_3_portraits import pilot as prior


def fixture():
    return [dict(file=j['file'], ratings='YYYY', corner_mark=False, quality_failure=False)
            for j in d.jobs()]


class Cast(unittest.TestCase):
    def test_fixed_plan(self):
        rows = d.jobs()
        self.assertEqual(d.fingerprint(d.plan()), '5fe9f64ec0bf8ec42b40253927232cccad0c33bdc6123596eaec927123b50d08')
        self.assertEqual(len(rows), 144)
        self.assertEqual(len({r['file'] for r in rows}), 144)
        self.assertEqual(len({r['prompt'] for r in rows}), 48)
        self.assertEqual(sorted(k for pair in d.RIVALS for k in pair), list(d.BRIEFS))
        for a,b in d.RIVALS:
            self.assertEqual(d.BRIEFS[a][-1], d.BRIEFS[b][-1])
        for r in rows:
            age, role, face, *cues = d.BRIEFS[r['brief']]
            self.assertGreaterEqual(age, 18)
            self.assertEqual(len(cues), 4)
            for cue in cues:
                self.assertIn(cue.lower(), r['prompt'].lower())
        for k in ('MODEL','REVISION','WIDTH','HEIGHT','STEPS','CFG','SEEDS'):
            self.assertEqual(getattr(d,k), getattr(prior,k))
        self.assertEqual([r['file'] for r in rows[:24]], [r['file'] for r in prior.jobs()])

    def test_maturity_bands(self):
        for age in (25, 34):
            self.assertIn('smooth forehead', d.maturity(age))
        self.assertIn('midlife', d.maturity(35))
        self.assertIn('Middle-aged', d.maturity(50))
        self.assertIn('wrinkles', d.maturity(60))
        for style in d.STYLES:
            self.assertNotIn('expressive age lines', d.prompt('01', style))
            self.assertIn('wrinkles', d.prompt('04', style))

    def test_bundle(self):
        for stage in ['setup', 'render']:
            src = bundle.cell(stage)
            self.assertNotIn('/Users/', src)
            self.assertNotIn('runs/', src)
            self.assertNotIn('review.json', src)
            compile(src, stage, 'exec')
        self.assertIn(d.REVISION, bundle.cell('setup'))
        self.assertIn('/content/pilot34', bundle.cell('render'))

    def test_priority_and_pair_gate(self):
        rows = fixture()
        rows[0]['ratings'] = 'YPNY'
        rows[1]['corner_mark'] = True
        rows[2]['quality_failure'] = True
        self.assertEqual(sel.select(rows)[0], rows[0])
        self.assertEqual(sel.report(rows)['selected']['passing_pairs'], 23)
        rows[0]['ratings'] = 'YYYY'
        self.assertEqual(sel.select(rows)[0], rows[0])
        self.assertEqual(sel.report(rows)['selected']['passing_pairs'], 24)
        self.assertEqual(sel.report(rows)['fixed_seed']['3303']['passing_pairs'], 23)
        self.assertEqual(sel.select(rows)[-1], rows[-1])
        self.assertEqual(sel.report(rows)['all_candidates']['clear'], 576)

    def test_review_errors(self):
        rows = fixture()
        for bad in (rows[::-1], rows[:-1], rows + [rows[-1]]):
            with self.assertRaises(ValueError):
                sel.select(bad)
        for field,value in [('ratings','XYZY'),('corner_mark',1),('quality_failure','no')]:
            with self.assertRaises(ValueError):
                sel.select([dict(rows[0], **{field:value})] + rows[1:])


@unittest.skipUnless(find_spec('PIL'), 'install portraits')
class Retrieval(unittest.TestCase):
    def test_all_and_exclusion(self):
        from experiments.m3_4_cast.evaluate import scores
        aligned = np.broadcast_to(np.eye(24)[:,None,None,:], (24,2,3,24))
        result = scores(aligned, [2]*48)
        self.assertEqual(result['all']['top1'], 144)
        self.assertEqual(result['exclude_seed']['beat_rival'], 144)
        self.assertEqual(result['selected']['top1'], 48)
        self.assertEqual(result['matched_four']['top1'], 24)
        same = scores(np.ones_like(aligned), [1]*48)
        self.assertEqual(same['selected']['top1'], 0)
        self.assertEqual(same['selected']['beat_rival'], 0)
        by_seed = np.broadcast_to(np.eye(72).reshape(24,1,3,72), (24,2,3,72))
        result = scores(by_seed, [0,1]*24)
        self.assertEqual(result['all']['top1'], 144)
        self.assertEqual(result['exclude_seed']['top1'], 0)
        self.assertEqual(result['selected']['top1'], 0)
