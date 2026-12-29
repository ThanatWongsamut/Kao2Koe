import contextlib
import hashlib
import io
import json
import unittest
import zipfile
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.m3_3_portraits import pilot, bundle

if find_spec('PIL'):
    from PIL import Image
    from experiments.m3_3_portraits import evaluate as ev, gallery


class Plan(unittest.TestCase):
    def test_matched_trios(self):
        rows = pilot.jobs()
        self.assertEqual(len(rows), 24)
        self.assertEqual(len({r['file'] for r in rows}), 24)
        self.assertEqual(len({r['prompt'] for r in rows}), 8)
        for key, (description, cues) in pilot.BRIEFS.items():
            self.assertEqual(len(cues), 4)
            for style in ('anime', 'realistic'):
                trio = [r for r in rows if r['brief'] == key and r['style'] == style]
                self.assertEqual([r['seed'] for r in trio], [3301, 3302, 3303])
                self.assertTrue(all(description in r['prompt'] for r in trio))
        self.assertEqual(pilot.fingerprint(pilot.plan()),
                         '102bdbc8491d290f25b4e23453367325b946770da8f1ac1aba3e304a7ecdbabd')

    def test_bundle(self):
        base = Path(pilot.__file__).parent
        registry = json.loads((base.parent/'m3_2_generators/releases.json').read_text())
        self.assertEqual(registry[pilot.MODEL]['revision'], pilot.REVISION)
        weights = json.loads((base/'weights.json').read_text())
        self.assertEqual(weights['vae/diffusion_pytorch_model.safetensors'],
                         registry[pilot.MODEL]['vae_sha256'])
        self.assertEqual(len(weights), 14)
        command = bundle.cell()
        self.assertIn(pilot.REVISION, (base/'prepare.py').read_text())
        self.assertNotIn('/Users/', command)
        self.assertNotIn('runs/m2', command)
        compile(command, '<pilot>', 'exec')
        self.assertNotIn('prepare.py', bundle.cell(setup=False))

    def test_colab_cell_forwards_output_and_failure(self):
        import sys
        namespace = {}
        exec(bundle.SUPERVISOR, namespace)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            namespace['run_stage']('test', [sys.executable, '-c', 'print("stage complete")'])
            with self.assertRaisesRegex(RuntimeError, 'status 2'):
                namespace['run_stage']('test', [sys.executable, '-c', 'raise SystemExit(2)'])
        self.assertIn('stage complete', output.getvalue())


@unittest.skipUnless(find_spec('PIL'), 'install portraits')
class Retrieval(unittest.TestCase):
    def test_alignment_and_ties(self):
        aligned = np.broadcast_to(np.eye(4)[:, None, None, :], (4, 2, 3, 4)).copy()
        summary = ev.metrics(aligned)
        self.assertEqual(summary['top1'], 24)
        self.assertEqual(summary['exclude_seed'], 24)
        self.assertEqual(summary['assignments_at_least_observed'], 1)
        aligned[:, 1] = np.roll(aligned[:, 1], 1, axis=0)
        self.assertEqual(ev.metrics(aligned)['top1'], 0)
        same = np.ones_like(aligned)
        self.assertEqual(ev.metrics(same)['top1'], 0)
        self.assertEqual(ev.metrics(same)['assignments_at_least_observed'], 24)
        with self.assertRaises(ValueError):
            ev.metrics(np.zeros_like(aligned))

    def test_exclude_seed(self):
        only_seed = np.broadcast_to(np.eye(12).reshape(4, 1, 3, 12), (4, 2, 3, 12))
        results = ev.metrics(only_seed)
        self.assertEqual(results['top1'], 24)
        self.assertEqual(results['exclude_seed'], 0)

    def test_reject_duplicate_pixels(self):
        with TemporaryDirectory() as tmp:
            rows = pilot.jobs()[:3]
            img = Image.new('RGB', (pilot.WIDTH, pilot.HEIGHT), 'blue')
            img.paste('white', (0, 0, 90, 90))
            f = io.BytesIO()
            img.save(f, 'PNG')
            raw = f.getvalue()
            manifest = dict(plan=pilot.fingerprint(pilot.plan()),
                            weights=hashlib.sha256(Path(pilot.__file__).with_name('weights.json').read_bytes()).hexdigest(),
                            images=[dict(file=r['file'], sha256=hashlib.sha256(raw).hexdigest()) for r in rows])
            with zipfile.ZipFile(Path(tmp)/'01-anime.zip', 'w') as z:
                for row in rows:
                    z.writestr(row['file'], raw)
                z.writestr('manifest.json', json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                ev.unpack(Path(tmp))

    def test_full_offline_layout_with_fixtures(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for start in range(0, 24, 3):
                rows = pilot.jobs()[start:start+3]
                name = rows[0]['brief']+'-'+rows[0]['style']
                manifest = dict(plan=pilot.fingerprint(pilot.plan()), weights=hashlib.sha256(
                    Path(pilot.__file__).with_name('weights.json').read_bytes()).hexdigest(),
                    images=[], gpu='fixture', dtype='fixture', cpu_blocks=0, packages={}, python='fixture')
                with zipfile.ZipFile(folder/(name+'.zip'), 'w') as z:
                    for index, r in enumerate(rows):
                        im = Image.new('RGB', (pilot.WIDTH, pilot.HEIGHT), 'black')
                        im.paste('white', (0, 0, 100+start+index, 100))
                        buf = io.BytesIO()
                        im.save(buf, 'PNG')
                        raw = buf.getvalue()
                        z.writestr(r['file'], raw)
                        manifest['images'].append(dict(file=r['file'], sha256=hashlib.sha256(raw).hexdigest()))
                    z.writestr('manifest.json', json.dumps(manifest))
            gallery.build(folder, folder/'test.html')
            html = (folder/'test.html').read_text()
            self.assertEqual(html.count('data:image/png;base64,'), 24)
            self.assertNotIn('https://', html)

    def test_review_labels_and_escaping(self):
        html = gallery.annotation({'cues': {'hair': 'Y', 'shape': 'P', 'pin': 'N', 'coat': 'Y'},
                                   'corner_mark': True, 'comment': '<b>example</b>'})
        self.assertIn('2/4 cues clear', html)
        self.assertIn('Possible corner mark', html)
        self.assertIn('partial', html)
        self.assertIn('unclear or missing', html)
        self.assertNotIn('<b>', html)


class PublishedRun(unittest.TestCase):
    def test_summary_matches_plan_and_totals(self):
        results = json.loads(Path(pilot.__file__).with_name('results.json').read_text())
        self.assertEqual(results['plan'], pilot.fingerprint(pilot.plan()))
        self.assertEqual(results['checked_images'], len(pilot.jobs()))
        self.assertEqual(len(results['panel_seconds']), 8)
        self.assertAlmostEqual(sum(results['panel_seconds']), 4477.30)
        for view in ('whole', 'center'):
            scores = results['retrieval'][view]
            self.assertEqual(scores['queries'], 24)
            self.assertEqual(scores['top1'], sum(scores['by_brief']))
            self.assertEqual(scores['top1'], sum(scores['by_query_style']))
            self.assertEqual(scores['top1'], 24)
            self.assertEqual(scores['exclude_seed'], 24)
            self.assertEqual(scores['assignments_at_least_observed'], 1)
            self.assertGreater(scores['same_brief'], scores['different_brief'])
