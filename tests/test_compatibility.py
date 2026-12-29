import json
import unittest
from pathlib import Path

from kao2koe import compatibility as c


def example():
    rows, parts = [], {m: {} for m in (*c.MODELS, 'pitch')}
    for i, register in enumerate(c.REGISTERS):
        k = str(i)
        rows.append(dict(character='example', clip=k, language='en', rank=i + 1,
                         target='F', register=register, pace_check='unscored'))
        for model in c.MODELS:
            parts[model][k] = {v + '_en': 0.4 if c.group(v) == 'F' else 0.2 for v in c.VOICES}
        parts['pitch'][k] = dict(hz=105 + 40 * i)
    return rows, parts


class CompatibilityTests(unittest.TestCase):
    def test_balanced_margin_language_and_exclusion(self):
        scores = {v + '_th': 0.2 for v in c.VOICES}
        scores.update(en1_th=0.8, en1_ja=0.9)
        self.assertAlmostEqual(c.margin(scores, 'th'), 0.1)
        self.assertEqual(c.margin(scores, 'th', 'en'), 0)
        scores['en1_th'] = float('nan')
        with self.assertRaises(ValueError):
            c.margin(scores, 'th')

    def test_unstable_subset_abstains(self):
        rows, parts = example()
        for v in c.VOICES:
            if c.group(v) == 'F':
                parts['wavlm']['0'][v + '_en'] = 0.9 if v.startswith('ja') else 0.1
        c.score_trio(rows, parts)
        self.assertEqual(rows[0]['full_pool'], 'F')
        self.assertEqual(rows[0]['presentation'], 'uncertain')
        self.assertTrue(rows[1]['listen_first'])
        self.assertEqual(c.consensus([0, 0.1]), '?')

    def test_no_forced_pick(self):
        rows, parts = example()
        for r in rows:
            r['target'] = 'M'
        c.score_trio(rows, parts)
        self.assertFalse(any(r['listen_first'] for r in rows))
        self.assertEqual(c.tally(rows)['all_mismatch'], 1)
        self.assertEqual(c.tally(rows)['ordered_trios'], 1)

    def test_register_and_missing_pitch(self):
        rows, parts = example()
        parts['pitch']['0']['hz'] = 148
        c.score_trio(rows, parts)
        self.assertTrue(rows[2]['listen_first'])
        parts['pitch']['0']['hz'] = 145
        c.score_trio(rows, parts)
        self.assertEqual(c.tally(rows)['register_uncertain'], 2)
        parts['pitch']['0']['hz'] = None
        c.score_trio(rows, parts)
        self.assertEqual(c.tally(rows)['register_uncertain'], 3)
        self.assertEqual(c.tally(rows)['has_both'], 0)

    def test_pace_by_line(self):
        rows = [dict(direction=name, seconds=t * scale, language=lang)
                for scale, lang in enumerate(c.LANGUAGES, 1)
                for name, t in [('velvet', 1), ('pulse', 2), ('breeze', 3), ('linen', 2)]]
        c.pace(rows)
        self.assertEqual([r['pace_check'] for r in rows], ['off', 'uncertain', 'aligned', 'unscored'] * 3)

    def test_exact_permutation_keeps_trios(self):
        rows = [dict(character=str(i), language=lang, domain=domain, target=t,
                     proxy=t, presentation='aligned', rank=rank)
                for lang in c.LANGUAGES for domain in ('anime', 'realistic')
                for i, t in enumerate('FFMM') for rank in (1, 2, 3)]
        self.assertEqual(c.permutation(rows), dict(assignments=6**6, mean=36, observed=72,
                                                   at_least_observed=1))
        self.assertEqual(c.permutation(rows, True)['mean'], 12)
        with self.assertRaises(ValueError):
            c.permutation(rows[1:])

    def test_public_counts(self):
        results = json.loads(Path('experiments/m2_6_compatibility/summary.json').read_text())
        total = results['overall']
        self.assertEqual((total['characters'], total['clips']), (24, 72))
        self.assertEqual(sum(total[k] for k in ('aligned', 'mismatch', 'uncertain')), 72)
        for field in ('domain', 'language', 'target'):
            for k, v in total.items():
                self.assertEqual(sum(block[k] for block in results[field].values()), v)
        self.assertEqual(results['permutation']['observed'], total['aligned'])
        self.assertEqual(results['rank1_permutation']['observed'], total['rank1_aligned'])
        self.assertEqual(sum(results['pace'].values()), 72)
        for block in results['controls'].values():
            self.assertEqual(sum(block[k] for k in ('aligned', 'mismatch', 'uncertain')), 12)
