import json
from importlib.util import find_spec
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

    def test_aggregate_consistency(self):
        result = json.loads((bundle.HERE/'results.json').read_text())
        self.assertEqual(result['plan'], d.fingerprint(d.plan()))
        self.assertEqual(result['baseline'], d.fingerprint(d.prior.plan()))
        self.assertEqual(result['batches'], len(bundle.PANELS))
        total = result['all_cases']
        self.assertEqual(total['original']['images'], len(d.jobs()))
        parts = [list(result[k].values()) for k in ('by_style', 'by_seed')]
        parts.append([row for group in result['by_prompt'].values() for row in group.values()])
        for part in parts:
            for key in ('pass_gained','pass_lost','cleared','introduced'):
                self.assertEqual(sum(r[key] for r in part), total[key])
            for model in ('original','qwen_2512'):
                for key in total[model]:
                    self.assertEqual(sum(r[model][key] for r in part), total[model][key])
            for r in part:
                self.assertEqual(r['pass_gained']-r['pass_lost'],
                                 r['qwen_2512']['passed']-r['original']['passed'])
        self.assertEqual(sum(result['briefs_by_pass_change'].values()),len({j['key'] for j in d.jobs()}))


@unittest.skipUnless(find_spec('PIL') and find_spec('numpy'), 'install portraits')
class Review(unittest.TestCase):
    def test_review(self):
        from experiments.m3_6_checkpoint import review
        patches, groups = review.layout()
        self.assertEqual(len(patches), 186)
        self.assertCountEqual(patches, [f for files in groups.values() for f in files])
        self.assertEqual(len(groups), 19)
        self.assertCountEqual(patches, [j['file'] for j in d.jobs()])
        form = dict(plan=d.fingerprint(d.plan()), reviewer='test', marks=['?']+['N']*185,
                    views={k:[dict(cues='YYPN',quality_failure=False) for f in v] for k,v in groups.items()})
        self.assertTrue(review.decode(form)[patches[0]]['corner_mark'])
        form['plan'] = d.fingerprint(d.prior.plan())
        with self.assertRaises(ValueError):
            review.decode(form)
        form['plan'] = d.fingerprint(d.plan())
        form['marks'].pop()
        with self.assertRaises(ValueError):
            review.decode(form)

    def test_pairing(self):
        from experiments.m3_6_checkpoint.evaluate import report
        jobs = d.jobs()
        rows = {j[k]:dict(ratings='YYYY', corner_mark=False, uncertain=False, quality_failure=False)
                for j in jobs for k in ('control','file')}
        rows[jobs[0]['control']].update(corner_mark=True, uncertain=True)
        rows[jobs[1]['file']].update(quality_failure=True)
        rows[jobs[-1]['file']].update(ratings='NNNN')
        result = report(rows)
        self.assertEqual(result['all_cases']['pass_gained'],1)
        self.assertEqual(result['all_cases']['pass_lost'],2)
        self.assertEqual(result['controls']['original']['images'],57)
        self.assertEqual(result['passes_if_uncertain_clean']['original'],186)
        self.assertEqual(result['attributes']['target']['before'],48)
        self.assertEqual(result['attributes']['target']['lost'],1)
        self.assertEqual(result['by_seed']['3303']['pass_lost'],1)
        self.assertEqual(result['passes_ignoring_marks'],
                         dict(original=186, qwen_2512=184, gained=0, lost=2))
        del rows[jobs[0]['file']]
        with self.assertRaises(ValueError):
            report(rows)
