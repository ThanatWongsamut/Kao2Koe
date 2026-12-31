"""Check saved public Hub metadata against the exact two revisions and weights."""
import hashlib
import json
from pathlib import Path
import sys

from . import design as d

CARD = 'db371596007403d9588e0d78d9798ecafa59bf7772fbdc12952e581b1562920b'


def verify(original, updated, card):
    if hashlib.sha256(card.read_bytes()).hexdigest() != CARD:
        raise ValueError('2512 model card changed')
    here = Path(__file__).parent
    result = {}
    for path, spec, root in [(original, d.prior, here.parent/'m3_3_portraits'), (updated, d, here)]:
        info = json.loads(path.read_text())
        if (info['id'], info['sha'], info['cardData']['license'], info['gated']) != (
                spec.MODEL, spec.REVISION, 'apache-2.0', False):
            raise ValueError('unexpected Hub metadata')
        files = {s['rfilename']:s for s in info['siblings']}
        weights = {key:s['lfs']['sha256'] for key, s in files.items() if key.endswith('.safetensors')}
        if weights != json.loads((root/'weights.json').read_text()):
            raise ValueError('weight manifest mismatch')
        result[spec.MODEL] = dict(license=info['cardData']['license'], weights=len(weights),
                                  notices=sorted(k for k in files if Path(k).name.upper().startswith(
                                      ('LICENSE','NOTICE','COPYING'))))
    return result


if __name__ == '__main__':
    print(json.dumps(verify(*map(Path, sys.argv[1:])), indent=2))
