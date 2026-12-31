from collections import Counter
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from experiments.m3_8_pairs import design as d, bundle


class Plan(unittest.TestCase):
    def test_reuse(self):
        items = d.candidates()
        self.assertEqual(d.fingerprint(d.plan()),
                         '3050f54520a9edb56e7153c78d061980fca1172dcdaa76c55916ebe190b7b436')
        self.assertEqual([j['file'] for j in items], [j['file'] for j in d.cast.jobs()])
        self.assertEqual(len(set(map(d.signature,items))),144)
        self.assertEqual(Counter(j['source'] for j in items),{'m3.6':27,'m3.7':30,'m3.8':87})
        for label,spec in [('m3.6',d.photo),('m3.7',d.tv),('m3.8',d)]:
            originals = {j['file']:j for j in spec.jobs()}
            for k in ['MODEL','REVISION','WIDTH','HEIGHT','STEPS','CFG','SEEDS']:
                self.assertEqual(getattr(spec,k),getattr(d,k))
            for j in items:
                if j['source']==label:
                    ref = originals[j['source_file']]
                    self.assertEqual(d.signature(j),d.signature(ref))
                    self.assertEqual(ref.get('arm','control'),'control')
        for i,panel in enumerate(bundle.PANELS):
            trio = d.jobs()[3*i:3*i+3]
            self.assertEqual([j['seed'] for j in trio],[3301,3302,3303])
            self.assertEqual({j['file'][:-9] for j in trio},{panel})
            self.assertEqual(len({(j['prompt'],j['negative']) for j in trio}),1)
        self.assertEqual(len(bundle.PANELS),29)

    def test_published_totals(self):
        report = json.loads(Path(d.__file__).with_name('results.json').read_text())
        self.assertEqual(report['plan'], d.fingerprint(d.plan()))
        self.assertEqual(sum(report['sources'].values()), report['checked_images'])
        self.assertEqual(report['new_batches']*3, report['sources']['m3.8'])
        visual = report['visual_review']
        decisions = report['readiness']['by_decision']
        self.assertEqual(sum(decisions.values()),24)
        self.assertEqual(24-decisions['portrait'],visual['selected']['passing_pairs'])
        self.assertEqual(visual['pair_coverage']['passed'],visual['selected']['passing_pairs'])
        for view in report['retrieval'].values():
            self.assertNotIn('by_brief',view['matched_four'])
            self.assertEqual(view['selected']['passing_pairs']['pairs'],24-decisions['portrait'])
            self.assertEqual(view['selected']['queries'],48)
        for view,field in [('whole','shortlist'),('center','shortlist_also_matching_center')]:
            count = decisions[field] if view=='whole' else report['readiness'][field]
            self.assertLessEqual(count,report['retrieval'][view]['selected']['passing_pairs']['both_directions'])

    def test_remote(self):
        self.assertIn(d.REVISION,bundle.cell('setup'))
        cell = bundle.cell('render',bundle.PANELS[1])
        compile(cell,'<render>','exec')
        self.assertIn('/content/pilot38',cell)
        script = cell.split("run_stage('Render',")[0]+'import pilot; print(pilot.fingerprint(pilot.plan()))'
        with tempfile.TemporaryDirectory() as tmp:
            digest = subprocess.check_output([sys.executable,'-c',script],cwd=tmp,text=True)
        self.assertEqual(digest.strip(),d.fingerprint(d.plan()))


@unittest.skipUnless(find_spec('PIL') and find_spec('numpy'), 'install portraits')
class Casting(unittest.TestCase):
    def test_gate(self):
        from experiments.m3_8_pairs import evaluate, review
        rows = [dict(file=j['file'],ratings='YYYY',quality_failure=False,corner_mark=False)
                for j in d.candidates()]
        for r in rows[:3]:
            r['ratings'] = 'PYYY'
        pairs = review.pair_form(rows)
        for p in pairs.values():
            p.update(coherent=True,note='fixture')
        pairs['02']['coherent'] = False
        matches = dict(whole=[True]*24,center=[True]*24)
        matches['whole'][2] = False
        matches['center'][3] = False
        decisions = evaluate.decide(rows,pairs,matches)
        self.assertEqual(evaluate.aggregate(decisions)['by_decision'],
                         dict(shortlist=21,portrait=1,consistency=1,retrieval=1))
        self.assertEqual(evaluate.aggregate(decisions)['shortlist_also_matching_center'],20)
        self.assertTrue(decisions['04']['files'][0].endswith('3303.png'))
        pairs['04']['files'].reverse()
        with self.assertRaises(ValueError):
            evaluate.decide(rows,pairs,matches)

    def test_retrieval(self):
        import numpy as np
        from experiments.m3_8_pairs.evaluate import mutual
        x = np.repeat(np.eye(4)[:,None,None,:],2,axis=1)
        self.assertEqual(mutual(x,[0]*8),[True]*4)
        x[0,1] = x[1,1]
        self.assertEqual(mutual(x,[0]*8),[False,False,True,True])
