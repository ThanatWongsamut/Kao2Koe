import copy
from importlib.util import find_spec
import json
from pathlib import Path
import unittest

if find_spec('PIL'):
    from kao2koe import presentation as p


@unittest.skipUnless(find_spec('PIL'), 'install the portraits extra')
class PairTests(unittest.TestCase):
    @staticmethod
    def panel():
        return [dict(character=str(i), clip=f'{i}-{rank}', rank=rank,
                     direction='example', letter='ABC'[rank - 1], language='th',
                     target='F', domain='anime', presentation='uncertain',
                     register_check='aligned') for i in range(24) for rank in (1, 2, 3)]

    def test_paired_effect_uses_characters(self):
        before = self.panel()
        after = copy.deepcopy(before)
        for j in range(3):
            after[j].update(presentation='aligned', clip='alternate' + str(j))
        stats = p.paired(before, after)
        self.assertEqual(stats['same_seed'], 69)
        self.assertEqual(stats['transitions']['uncertain']['aligned'], 3)
        self.assertEqual(stats['characters']['aligned']['gained'], 1)
        self.assertEqual(stats['characters']['has_alignment']['delta_pp'], 4.17)
        self.assertEqual(stats, p.paired(before, after))

    def test_reject_out_of_order_or_changed_pairs(self):
        rows = self.panel()
        for field in ('character', 'letter', 'domain', 'language', 'direction', 'rank', 'target'):
            new = copy.deepcopy(rows)
            new[0][field] = 'different'
            with self.subTest(field=field), self.assertRaises(ValueError):
                p.paired(rows, new)
        with self.assertRaises(ValueError):
            p.paired(rows, rows[:-1])

    def test_identical_selection(self):
        rows = self.panel()
        stats = p.paired(rows, rows)
        for metric in stats['characters'].values():
            self.assertEqual(metric['unchanged'], 24)
            self.assertEqual(metric['interval_pp'], [0, 0])


class PublicationTests(unittest.TestCase):
    def test_aggregate_consistency(self):
        location = Path('experiments/m2_7_presentation')
        results = json.loads((location / 'comparison.json').read_text())
        baseline = json.loads((location.parent / 'm2_6_compatibility/summary.json').read_text())
        original = baseline['overall']
        self.assertEqual(results['baseline']['overall'], original)
        self.assertEqual(results['controls'], baseline['controls'])
        self.assertEqual(results['paired']['fixed_seed']['same_seed'], 72)
        for arm in ('fixed_seed', 'selected'):
            overall = results[arm]['overall']
            self.assertEqual((overall['characters'], overall['clips']), (24, 72))
            matrix = results['paired'][arm]['transitions']
            for state in ('aligned', 'mismatch', 'uncertain'):
                self.assertEqual(sum(matrix[state].values()), original[state])
                self.assertEqual(sum(r[state] for r in matrix.values()), overall[state])
            for field in ('language', 'domain', 'target'):
                for k, n in overall.items():
                    self.assertEqual(sum(g[k] for g in results[arm][field].values()), n)
            for field, metric in results['paired'][arm]['characters'].items():
                self.assertEqual(sum(metric[k] for k in ('lost', 'unchanged', 'gained')), 24)
                denom = 72 if field in ('aligned', 'mismatch') else 24
                self.assertAlmostEqual(metric['delta_pp'], 100*(overall[field]-original[field])/denom, 2)
        for group in results['auditions'].values():
            self.assertEqual(group['raw_takes'], 216)
            self.assertEqual(group['candidates'], 72)
