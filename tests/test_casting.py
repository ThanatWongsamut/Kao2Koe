import copy
from importlib.util import find_spec
import unittest

if find_spec('PIL'):
    from kao2koe import casting as k


@unittest.skipUnless(find_spec('PIL'), 'install the portraits extra')
class FeedbackTests(unittest.TestCase):
    def example(self):
        rows, cards, hashes = [], [], {}
        for i in range(24):
            cid = f'demo{i}'
            pairs, picks = [], {}
            for letter in 'ABC':
                hashes[cid, letter] = {v: cid + letter + v for v in ('M2.6', 'M2.7')}
                versions = [dict(version=v, sha256=d) for v, d in hashes[cid, letter].items()]
                pairs.append(dict(letter=letter, versions=versions))
                picks[letter] = dict(choice='neither', hiddenAtChoice=True)
                rows.append(dict(character=cid, letter=letter, direction='name'+letter, brief_age=33))
            cards.append(dict(id=cid, picks=picks, notes='ignore this', pairs=pairs))
        return dict(schema='kao2koe.private27', review=cards), rows, hashes

    def test_join(self):
        review, rows, hashes = self.example()
        feedback = k.consume(review, rows[::-1], hashes)
        self.assertEqual(feedback['demo0']['nameB'], dict(letter='B', choice='neither', age=33))
        self.assertNotIn('ignore this', str(feedback))

    def test_invalid_review(self):
        review, rows, hashes = self.example()
        for case in ('duplicate', 'missing', 'changed', 'revealed', 'unknown'):
            broken = copy.deepcopy(review)
            card = broken['review'][1]
            if case == 'duplicate':
                card['id'] = 'demo0'
            if case == 'missing':
                card['pairs'].pop()
            if case == 'changed':
                card['pairs'][0]['versions'][0]['sha256'] = 'changed'
            if case == 'revealed':
                card['picks']['C']['hiddenAtChoice'] = False
            if case == 'unknown':
                card['picks']['A']['choice'] = 'user text'
            with self.subTest(case=case), self.assertRaises(ValueError):
                k.consume(broken, rows, hashes)

    def test_age_and_alternatives(self):
        d = dict(id='velvet', register='low', voice='Original design.')
        for age, word in [(25, 'young adult'), (50, 'middle-aged'), (70, 'older adult')]:
            for choice in ('tie', 'neither', 'M2.6', 'M2.7'):
                prompt = k.design(d, 'F', dict(choice=choice, age=age))
                self.assertIn(word, prompt)
                self.assertIn(f'woman, {age} years old', prompt)
                self.assertEqual(d['voice'] in prompt, choice in ('tie', 'M2.7'))
        for age in (17, True, '35', 101):
            with self.assertRaises(ValueError):
                k.design(d, 'M', dict(choice='tie', age=age))


@unittest.skipUnless(find_spec('PIL'), 'install the portraits extra')
class CastingSelectionTests(unittest.TestCase):
    def grid(self):
        rows = [dict(character='demo', clip=reg+str(t), register=reg, take=t,
                     technical_flag=False, medium_edits=0, pace_ok=False,
                     hz=[120, 160, 200][i] if t == 2 else 155)
                for i, reg in enumerate(('low', 'middle', 'high')) for t in range(1, 4)]
        table = {r['clip']: {s['clip']: .2 for s in rows} for r in rows}
        return rows, table

    def test_pitch_and_delivery(self):
        from kao2koe.feedback import choose
        rows, sims = self.grid()
        rows[4]['pace_ok'] = True
        self.assertEqual([r['take'] for r in choose(rows, sims)], [2, 2, 2])
        rows[4]['hz'] = None
        self.assertEqual([r['take'] for r in choose(rows, sims)], [2, 1, 2])
        with self.assertRaises(ValueError):
            choose(rows[:-1], sims)

    def test_quality_guards(self):
        from kao2koe.feedback import choose
        rows, sims = self.grid()
        rows[1]['technical_flag'] = True
        rows[7]['medium_edits'] = 2
        rows[4]['pace_ok'] = True
        for r in rows:
            sims[r['clip']]['middle2'] = .29
        self.assertEqual([r['take'] for r in choose(rows, sims)], [1, 1, 1])
        for r in rows:
            sims[r['clip']]['middle2'] = .27
        self.assertEqual([r['take'] for r in choose(rows, sims)], [1, 2, 1])

    def test_age_bands_and_delivery(self):
        from kao2koe.feedback import pace_match
        from kao2koe.age_screen import band
        self.assertEqual([band(x) for x in [39.9, 40, 59.9, 60]],
                         ['under40', '40to59', '40to59', '60plus'])
        self.assertTrue(pace_match(2.2, 'slow', 2))
        self.assertTrue(pace_match(1.8, 'quick', 2))
        self.assertTrue(pace_match(2.05, 'steady', 2))
        self.assertFalse(pace_match(2, 'quick', 2))


class PublicationTests(unittest.TestCase):
    def test_totals_and_pairs(self):
        import json
        from pathlib import Path
        folder = Path('experiments/m2_8_casting')
        report = json.loads((folder / 'comparison.json').read_text())
        prior = json.loads((folder.parent / 'm2_7_presentation/comparison.json').read_text())
        baseline = report['baseline']['overall']
        for field, count in prior['selected']['overall'].items():
            self.assertEqual(count, baseline[field])
        self.assertEqual(report['matched_seed_count']['fixed_seed'], 72)
        self.assertEqual(report['standard']['overall']['technical_flags'],
                         report['selected']['overall']['technical_flags'])
        for arm in ('baseline', 'fixed_seed', 'standard', 'selected'):
            overall = report[arm]['overall']
            self.assertEqual((overall['characters'], overall['clips']), (24, 72))
            self.assertEqual(sum(overall[x] for x in ('aligned', 'mismatch', 'uncertain')), 72)
            for group in ('language', 'domain', 'age_group'):
                for field in ('n', 'characters', 'aligned', 'mismatch', 'uncertain', 'band_matches',
                              'ordered_trios', 'delivery', 'has_age_and_presentation', 'medium', 'small'):
                    self.assertEqual(sum(g[field] for g in report[arm][group].values()), overall[field])
            if arm in ('baseline', 'selected'):
                for field in ('n', 'delivery', 'band_matches'):
                    self.assertEqual(sum(g[arm][field] for g in report['prior_feedback'].values()),
                                     overall[field])
            if arm != 'baseline':
                effects = report['effects_vs_baseline'][arm]
                for metric, field, scale in [('error_years', 'mean_error', 1),
                                             ('band_match', 'band_matches', 72),
                                             ('pace_ok', 'delivery', 72),
                                             ('wavlm_panel_mean', 'wavlm_mean', 1)]:
                    delta = (overall[field] - baseline[field]) / scale
                    self.assertAlmostEqual(effects[metric]['delta'], delta, delta=0.011)
