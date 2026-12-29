from importlib.util import find_spec
import json
from pathlib import Path
import unittest

import numpy as np

if find_spec('PIL'):
    from kao2koe import adaptive as d
    from kao2koe import adaptive_results as ar


@unittest.skipUnless(find_spec('PIL'), 'install the portraits extra')
class AdaptiveTests(unittest.TestCase):
    def test_review_boundaries(self):
        card = dict(picks={'A': dict(choice='M2.8', hiddenAtChoice=True, previouslyRevealed=False)},
                    age={}, personality={}, reason={}, notes='never copy this into a prompt')
        self.assertIsNone(d.answers(card, 'A')['age_choice'])
        self.assertNotIn('notes', d.answers(card, 'A'))
        card['picks']['A']['previouslyRevealed'] = True
        with self.assertRaises(ValueError):
            d.answers(card, 'A')

    def test_anchor_rules(self):
        pair = [dict(hz=100, presentation='aligned'), dict(hz=150, presentation='uncertain')]
        def selected(choice, reason=None):
            return d.preferred(pair, dict(picks=choice, reason=reason))
        self.assertEqual(selected('M2.8'), [150])
        self.assertEqual(selected('neither'), [])
        self.assertEqual(selected('M2.7', 'Pitch'), [])
        self.assertEqual(selected('tie'), [100, 150])
        pair[0]['presentation'] = 'mismatch'
        self.assertEqual(selected('tie'), [150])
        pair[1]['hz'] = None
        self.assertEqual(selected('tie'), [])

    def test_adaptive_range(self):
        x = d.bounds(145, [], [], 'high', dict(picks='neither', reason=None))
        self.assertLess(x['center'], 145)
        self.assertEqual(ar.pitch_result(x['low'], x), 'inside')
        self.assertEqual(ar.pitch_result(x['high'] + .1, x), 'above')
        self.assertEqual(ar.pitch_result(None, x), 'uncertain')
        y = d.bounds(145, [500], [500], 'low', dict(picks='M2.8', reason=None))
        self.assertLessEqual(y['center'], 145 * 2**(4/12)+.01)
        self.assertAlmostEqual(12*np.log2(y['high']/y['low']), 8, places=2)
        self.assertEqual(y['pitch'], 'lift')

    def test_age_prompt(self):
        entry = dict(age=72, age_choice='neither', reason='Audio quality',
                     role='patient and reassuring', tempo='steady', pitch='center',
                     low=100, center=120, high=160)
        self.assertIn('elderly woman aged 72', d.design('F', entry, 'en'))
        self.assertIn('fully voiced', d.design('F', entry, 'en'))
        with self.assertRaises(ValueError):
            d.design('F', dict(entry, role='inject)script'), 'en')

    def test_audio_and_quality_guards(self):
        rows = [dict(character='test', rank=i, take=j, clip=f'{i}-{j}', language='en',
                     low_hf=int(j == 1), technical_flag=False, medium_edits=0,
                     pitch_fit='inside' if j != 2 else 'below', pace_ok=False)
                for i in (1, 2, 3) for j in (1, 2, 3)]
        sims = {'new-'+r['clip']: {'new-'+s['clip']: .25 for s in rows} for r in rows}
        self.assertEqual([r['take'] for r in ar.choose(rows, sims)], [3, 3, 3])
        self.assertEqual([r['take'] for r in ar.choose(rows, sims, use_spectrum=False)], [1, 1, 1])
        rows[1]['medium_edits'] = 1
        rows[2]['technical_flag'] = True
        self.assertEqual(ar.choose(rows, sims)[0]['take'], 1)
        for r in rows:
            r['language'] = 'ja'
        self.assertEqual([r['take'] for r in ar.choose(rows, sims)], [1, 1, 1])


@unittest.skipUnless(find_spec('PIL') and find_spec('scipy'), 'install portraits and similarity')
class EnglishTests(unittest.TestCase):
    def test_alignment_and_frequency(self):
        from kao2koe.audio_audit import align, waveform
        x = np.random.default_rng(29).normal(0, .07, 48000)
        delay, gain, ratio = align(x, np.r_[np.zeros(336), x*.8])
        self.assertEqual(delay, 336)
        self.assertAlmostEqual(gain, .8)
        self.assertGreater(ratio, 100)
        self.assertEqual(waveform(x)['low_hf'], 0)
        sine = np.sin(2*np.pi*1000*np.arange(48000)/48000)*.5
        self.assertEqual(waveform(sine)['low_hf'], 1)
        sine[12000:26400] = 0
        self.assertEqual(waveform(sine)['silence_ms'], 300)
        with self.assertRaises(ValueError):
            waveform(np.zeros(48000))


class PublishedComparisonTests(unittest.TestCase):
    def test_paired_coverage_and_replay(self):
        root = Path(__file__).resolve().parents[1] / 'experiments'
        old = json.loads((root / 'm2_8_casting/comparison.json').read_text())['selected']
        data = json.loads((root / 'm2_9_adaptive/comparison.json').read_text())
        self.assertEqual(data['generation']['takes'], 216)
        self.assertEqual(data['same_seed']['fixed_seed'], 72)
        for name in ('baseline', 'fixed_seed', 'standard', 'selected'):
            s = data[name]['overall']
            self.assertEqual((s['characters'], s['clips']), (24, 72))
            self.assertEqual(s['inside'] + s['above'] + s['below'] + s['pitch_uncertain'], 72)
            self.assertEqual([r['clips'] for r in data[name]['language'].values()], [24] * 3)
            audio = data['english'][name]
            self.assertEqual([audio[k]['recordings'] for k in ('tagged', 'other')], [8, 16])
            self.assertEqual(s['english_low_hf'], sum(r['low_hf'] for r in audio.values()))
        for field, value in data['baseline']['overall'].items():
            if field in old['overall']:
                self.assertEqual(value, old['overall'][field], field)
        self.assertEqual(sum(data['review']['picks'].values()), 72)
        self.assertEqual(sum(data['review']['pitch_directions'].values()), 72)
