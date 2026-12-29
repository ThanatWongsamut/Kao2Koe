from collections import Counter
from hashlib import sha256
import json
import unittest

from experiments.m3_2_generators import verify as evidence


class GeneratorReview(unittest.TestCase):
    def test_release_coverage(self):
        rows = json.loads(evidence.REGISTER.read_text())
        self.assertEqual(Counter(r['review'] for r in rows.values()),
                         dict(local_candidate=1, explicit_conditions=1, conditional=3,
                              hold=5, component=6, excluded=1))
        self.assertEqual(sum(len(r['documents']) for r in rows.values()), 49)
        for r in rows.values():
            self.assertRegex(r['revision'], r'^[0-9a-f]{40}$')
            for value in r['documents'].values():
                self.assertRegex(value, r'^[0-9a-f]{64}$')
        self.assertEqual(rows['MiniMaxAI/MiniMax-H3-Image']['review'], 'excluded')
        qwen = rows['Qwen/Qwen-Image']
        self.assertEqual(qwen['review'], 'local_candidate')
        self.assertIn('LICENSE', qwen['documents'])
        self.assertEqual(rows['nvidia/Cosmos-Predict2-2B-Text2Image']['review'], 'explicit_conditions')
        for name in ('Tongyi-MAI/Z-Image', 'Tongyi-MAI/Z-Image-Turbo'):
            self.assertEqual(rows[name]['vae_sha256'], rows['black-forest-labs/FLUX.1-schnell']['vae_sha256'])
            self.assertEqual(rows[name]['review'], 'hold')

    def test_check_is_sensitive_to_documents_gate_and_weight_metadata(self):
        data = dict(id='test/release', sha='1'*40, gated='auto',
                    cardData=dict(license='other', license_name='example', extra_gated_prompt='v1'),
                    siblings=[dict(rfilename=evidence.VAE, size=20, lfs=dict(sha256='0'*64)),
                              dict(rfilename='vae/model.fp16.safetensors', size=10)])
        row = dict(**evidence.snapshot(data), review='hold',
                   documents={'LICENSE': sha256(b'v1').hexdigest()})
        self.assertEqual(row['component_bytes'], 20)

        def check(content=b'v1'):
            def fetch(url):
                self.assertIn(data['sha'], url)
                return content if url.endswith('/LICENSE') else json.dumps(data).encode()
            return evidence.verify(data['id'], row, fetch)

        self.assertEqual(check(), 1)
        with self.assertRaises(ValueError):
            check(b'v2')
        data['cardData']['extra_gated_prompt'] = 'v2'
        with self.assertRaises(ValueError):
            check()
        data['cardData']['extra_gated_prompt'] = 'v1'
        data['siblings'][0]['lfs']['sha256'] = '2'*64
        with self.assertRaises(ValueError):
            check()

    def test_rejects_unpinned_or_unexpected_paths(self):
        with self.assertRaises(ValueError):
            evidence.verify('org/model', {'revision': 'main'}, self.fail)
        with self.assertRaises(ValueError):
            evidence.verify('org/model/other', {'revision': 'a'*40}, self.fail)
