import json
from pathlib import Path
import unittest

from experiments.m3_6_checkpoint import design as d, bundle


class Matched(unittest.TestCase):
    def test_cases(self):
        self.assertEqual(d.fingerprint(d.plan()),'93de9264c4f327f6a5f7f80e2781f518752cc30a450d241b5e76c6f448b91e90')
        old = {j['file']: j for j in d.prior.jobs() if j['arm'] != 'replay'}
        keys = {j['control'] for j in old.values()}
        self.assertEqual(len(keys), 57)
        old.update({j['file']:dict(j,negative=d.NEGATIVE) for j in d.prior.base.jobs() if j['file'] in keys})
        self.assertEqual(len(d.jobs()),186)
        self.assertEqual(set(old),{j['control'] for j in d.jobs()})
        for j in d.jobs():
            for k in ('style','seed','prompt','negative'):
                self.assertEqual(j[k],old[j['control']][k])
        self.assertEqual(len(set(bundle.PANELS)),62)
        for i, panel in enumerate(bundle.PANELS):
            trio = d.jobs()[3*i:3*i+3]
            self.assertEqual(tuple(r['seed'] for r in trio),d.SEEDS)
            self.assertTrue(all(j['file'][:-9]==panel for j in trio))

    def test_release(self):
        old, new = [json.loads((folder/'weights.json').read_text()) for folder in (bundle.BASE,bundle.HERE)]
        self.assertEqual(set(old),set(new))
        self.assertEqual(len(new),14)
        for path in new:
            self.assertEqual(old[path]!=new[path],path.startswith('transformer/'))
        self.assertIn(d.REVISION,bundle.cell('setup'))
        for stage in ['render','setup']:
            src = bundle.cell(stage)
            compile(src, stage, 'exec')
            self.assertNotIn('/Users/',src)
            self.assertNotIn('review.json',src)
        with self.assertRaises(ValueError):
            bundle.cell('render','bad')
