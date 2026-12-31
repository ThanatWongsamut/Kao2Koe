from collections import Counter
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

    def test_remote(self):
        self.assertIn(d.REVISION,bundle.cell('setup'))
        cell = bundle.cell('render',bundle.PANELS[1])
        compile(cell,'<render>','exec')
        self.assertIn('/content/pilot38',cell)
        script = cell.split("run_stage('Render',")[0]+'import pilot; print(pilot.fingerprint(pilot.plan()))'
        with tempfile.TemporaryDirectory() as tmp:
            digest = subprocess.check_output([sys.executable,'-c',script],cwd=tmp,text=True)
        self.assertEqual(digest.strip(),d.fingerprint(d.plan()))
