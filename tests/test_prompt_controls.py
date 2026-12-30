import unittest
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
