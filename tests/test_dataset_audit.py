import io
import json
from pathlib import Path
import unittest

import numpy as np
import soundfile as sf

from experiments.m3_1_datasets import audit


HERE = Path(__file__).resolve().parents[1] / 'experiments/m3_1_datasets'


class SourceAudit(unittest.TestCase):
    def test_identity_uses_position_and_keeps_same_name_separate(self):
        concepts = [dict(concept='A B', _row_index=1), dict(concept='ＡＢ', _row_index=0)]
        rows = [dict(persona_index=i, persona_id=f'persona_{i:03}', persona_name='AB',
                     utterance_index=j, utterance_category='original', utterance_text='Hello')
                for i in range(2) for j in range(2)]
        result = audit.link(rows, concepts)
        self.assertEqual(result['personas'], 2)
        self.assertEqual(result['unique_names'], 1)
        self.assertEqual(result['name_in_concept'], 2)
        self.assertEqual(result['positional_id_equals_internal'], 0)
        self.assertEqual(result['distinct_persona_scripts'], 2)
        self.assertEqual(result['shared_texts'], 1)
        with self.assertRaises(ValueError):
            audit.link(rows + [rows[0]], concepts)
        with self.assertRaises(ValueError):
            audit.link([dict(rows[0], persona_index=-1)], concepts)

    def test_peaks_and_duplicates(self):
        def test_audio(x):
            f = io.BytesIO()
            sf.write(f, np.asarray(x, dtype='float32'), 24000, format='WAV', subtype='FLOAT')
            return audit.measure(f.getvalue())
        one = test_audio([0, 1, 0, 0])
        run = test_audio([0, .99995, -.99995, .99995])
        res = audit.quality([one, run, run])
        self.assertEqual(res['three_near'], 2)
        self.assertEqual(res['peak_ge_one'], 1)
        self.assertEqual(res['duplicate_pcm_excess'], 1)
        with self.assertRaises(ValueError):
            test_audio([0, np.nan])

    def test_crema_never_matches_by_actor_alone(self):
        obj = dict(sha='1658cd342dff90010aa843eaeebd53610a08b1dc', truncated=False,
                   tree=[dict(type='blob', path=f'{folder}/person_{line}.{suffix}')
                         for folder, suffix, line in [('AudioWAV', 'wav', 1), ('VideoFlash', 'flv', 1),
                                                      ('AudioWAV', 'wav', 2), ('VideoFlash', 'flv', 3)]])
        self.assertEqual(audit.crema(obj)['matched'], 1)
        self.assertEqual(audit.crema(obj)['unmatched'], 2)
        with self.assertRaises(ValueError):
            audit.crema(dict(obj, truncated=True))

    def test_published_totals(self):
        report = json.loads((HERE/'results.json').read_text())
        lang = json.loads((HERE/'language.json').read_text())
        index = report['laion']['index']
        self.assertEqual(sum(x['rows'] for x in index.values()), 6064)
        self.assertEqual(sum(lang['top'].values()), index['char']['rows'])
        for summary in report['laion']['character_audio'].values():
            self.assertEqual(summary['clips'], 1336)
            self.assertEqual(sum(summary['rates'].values()), summary['clips'])
        ja = report['aituber']
        self.assertEqual(ja['rows'], sum(ja['categories'].values()))
        self.assertEqual(ja['one_reference'], ja['personas'])
        self.assertEqual(ja['name_in_concept'], 195)
        self.assertEqual(ja['sample_lines']['clips'] + ja['sample_references']['clips'], 300)
        self.assertEqual(report['crema']['matched'], 7442)
        ta = report['talking_avatar']
        self.assertEqual(ta['clips'], sum(ta['languages'].values()))
        self.assertLessEqual(ta['refs_multilingual'] + ta['refs_one_clip'], ta['refs'])
