import unittest
from importlib.util import find_spec
from experiments.m3_5_prompts import design as d, bundle


class Controls(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(d.fingerprint(d.plan()), '9347ba698480a86cfd7246798e551ed770b88b10b471cccc5b07882f6023cd39')
        self.assertEqual(d.plan()['baseline'], '5fe9f64ec0bf8ec42b40253927232cccad0c33bdc6123596eaec927123b50d08')
        jobs = d.jobs()
        self.assertEqual(len(set(j['file'] for j in jobs)), 132)
        controls = {r['file']:r for r in d.base.jobs()}
        for i in range(0, len(jobs), 3):
            trio = jobs[i:i+3]
            self.assertEqual(tuple(r['seed'] for r in trio), d.SEEDS)
            self.assertEqual(len({(j['prompt'], j['negative'], j['brief'], j['style']) for j in trio}), 1)
        for j in jobs:
            old = controls[j['control']]
            self.assertEqual([j['key'], j['style'], j['seed']], [old['brief'],old['style'],old['seed']])
            self.assertEqual(j['prompt'] != old['prompt'], j['arm'] not in ('replay','omitneg'))
            self.assertEqual(j['negative'] != d.NEGATIVE, j['arm'] in ('omitneg','omitboth'))
            if j['arm'] in d.EDITS:
                key, index, replacement = d.EDITS[j['arm']]
                original = d.base.BRIEFS[key][index+3]
                self.assertEqual(j['prompt'].replace(replacement, original[0].upper()+original[1:]), old['prompt'])

    def test_cells(self):
        for stage in ['setup', 'render']:
            src = bundle.cell(stage)
            compile(src, stage, 'exec')
            self.assertNotIn('/Users/', src)
            self.assertNotIn('review.json', src)
        self.assertIn('pilot35', bundle.cell('render','bun-03'))
        with self.assertRaises(ValueError):
            bundle.cell('render','unknown')
        first = 'lenses-12-realistic'
        self.assertEqual(len(bundle.PANELS[bundle.PANELS.index(first):]), 7)
        self.assertIn("start_panel='lenses-12-realistic'", bundle.cell('render',start_panel=first))
        with self.assertRaises(ValueError):
            bundle.cell('render','bun-03',first)


@unittest.skipUnless(find_spec('PIL'), 'install portraits')
class PairedReview(unittest.TestCase):
    def test_mask_and_scoring(self):
        from experiments.m3_5_prompts.review import layout, decode
        from experiments.m3_5_prompts.evaluate import report
        corners, groups = layout()
        self.assertEqual(len(corners), 186)
        self.assertEqual(sorted(corners), sorted(f for names in groups.values() for f in names))
        self.assertFalse(any('replay' in f for f in corners))
        self.assertEqual(len(set(corners)), 186)
        form = dict(plan=d.fingerprint(d.plan()), reviewer='test', marks=['N']*186,
                    views={k:[dict(cues='YYYY', quality_failure=False) for _ in v] for k,v in groups.items()})
        form['marks'][corners.index('01-realistic-3301.png')] = '?'
        form['marks'][corners.index('omitpos-01-realistic-3302.png')] = 'Y'
        rows = decode(form)
        old = {f:dict(v) for f,v in rows.items()}
        rows['03-realistic-3303.png']['ratings'] = 'PYYY'
        rows['bun-03-realistic-3303.png']['ratings'] = 'YYNY'
        summary = report(rows, old)
        self.assertEqual(summary['controls']['shuffled']['images'], 57)
        self.assertEqual(summary['controls']['cue_disagreements'], 1)
        self.assertEqual(summary['treatments']['images'], 129)
        self.assertEqual(summary['attribute_trials']['tests'], 48)
        arm = summary['corners']['realistic']['omitpos']
        self.assertEqual(arm['control']['uncertain'], 1)
        self.assertEqual(arm['variant']['marks_by_seed'], {'3301':0,'3302':1,'3303':0})
        self.assertEqual((arm['cleared'],arm['introduced']), (1,1))
        # The shared 03 control also fails its bun cue, giving a second pass gain.
        self.assertEqual((arm['pass_gained'],arm['pass_lost']), (2,1))
        self.assertEqual(summary['attributes']['bun']['realistic']['target'],
                         dict(before=2, after=3, gained=1, lost=0, other_clear_lost=1))
        for bad in [dict(reviewer=''), dict(plan='old'), dict(marks=['N']), dict(views={})]:
            with self.assertRaises(ValueError):
                decode({**form, **bad})
