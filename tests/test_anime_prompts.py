import subprocess
import sys
import tempfile
import unittest

from experiments.m3_7_anime import bundle, design as d


class AnimePrompts(unittest.TestCase):
    def test_matched(self):
        self.assertEqual(d.fingerprint(d.plan()),
                         'bf2729e5b5f9adec3a9f01d4581ea20449e196417dae7dea37a5c4738f300c6b')
        baseline = d.baseline.plan()
        self.assertEqual(d.plan()['baseline'],
                         '93de9264c4f327f6a5f7f80e2781f518752cc30a450d241b5e76c6f448b91e90')
        for k in ('model', 'revision', 'width', 'height', 'steps', 'true_cfg_scale'):
            self.assertEqual(d.plan()[k], baseline[k])
        old = [j for j in baseline['jobs'] if j['style']=='anime']
        jobs = d.jobs()
        self.assertEqual(len({j['key'] for j in jobs}), 10)
        self.assertEqual(len({j['file'] for j in jobs}), 63)
        self.assertEqual(len({j['control'] for j in jobs}), 63)
        for a,b in zip(old, jobs, strict=True):
            self.assertEqual(a['file'], b['control'])
            for k in ('arm','key','style','seed'):
                self.assertEqual(a[k], b[k])
            self.assertEqual(a['prompt'], b['prompt'].replace(d.PREFIX,d.ORIGINAL,1))
            self.assertEqual(b['negative'], a['negative']+', '+d.EXTRA)
        self.assertEqual(len(set(bundle.PANELS)),21)
        for i, panel in enumerate(bundle.PANELS):
            group = jobs[3*i:3*i+3]
            self.assertEqual(tuple(j['seed'] for j in group), (3301,3302,3303))
            self.assertEqual(len({(j['prompt'],j['negative']) for j in group}),1)
            self.assertTrue(all(j['file'][:-9]==panel for j in group))

    def test_remote_design(self):
        self.assertIn(d.REVISION, bundle.cell('setup'))
        with self.assertRaises(ValueError):
            bundle.cell('render','unknown')
        cell = bundle.cell('render',bundle.PANELS[1])
        compile(cell, '<render>', 'exec')
        self.assertIn('/content/pilot37',cell)
        self.assertNotIn('/Users/',cell)
        # Exercise the standalone imports without starting inference.
        script = cell.split("run_stage('Render',")[0] + 'import pilot; print(pilot.fingerprint(pilot.plan()))'
        with tempfile.TemporaryDirectory() as root:
            digest = subprocess.check_output([sys.executable,'-c',script],cwd=root,text=True)
        self.assertEqual(digest.strip(),d.fingerprint(d.plan()))
