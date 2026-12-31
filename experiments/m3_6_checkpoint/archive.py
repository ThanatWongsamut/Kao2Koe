"""Package the paired PNGs and their provenance for private review only."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

from . import design as d, evaluate


def export(controls, old, new, name):
    rows = evaluate.ratings(old, new)
    sources = [(controls, d.prior.base, 'original'), (old, d.prior, 'original'), (new, d, '2512')]
    reviewers = [json.loads((root/'blind/review.json').read_text())['reviewer'] for root in (old, new)]
    provenance = dict(purpose='Private checkpoint comparison. No training or publication approval.',
                      reviewers=reviewers, plan=d.plan(), original=d.prior.plan(), controls=d.prior.base.plan())
    with zipfile.ZipFile(name, 'x') as out:
        out.writestr('provenance.json', json.dumps(provenance,indent=2))
        out.writestr('ratings.json', json.dumps(rows,indent=2))
        copied = set()
        for root, spec, label in sources:
            jobs = spec.jobs()
            for i in range(0,len(jobs),3):
                if jobs[i]['file'] not in rows:
                    continue
                panel = jobs[i]['file'][:-9]
                with zipfile.ZipFile(root/(panel+'.zip')) as src:
                    meta = json.loads(src.read('manifest.json'))
                    if meta['plan'] != d.fingerprint(spec.plan()):
                        raise ValueError('incorrect plan')
                    for record, job in zip(meta['images'], jobs[i:i+3], strict=True):
                        f = record['file']
                        blob = src.read(f)
                        if f != job['file'] or f in copied or hashlib.sha256(blob).hexdigest() != record['sha256']:
                            raise ValueError('incorrect image')
                        out.writestr(label+'/'+f, blob)
                        copied.add(f)
                    out.writestr(label+'/'+panel+'.json', json.dumps(meta,indent=2))
        if copied != set(rows) or len(copied) != 2*len(d.jobs()):
            raise ValueError('incomplete archive')


if __name__ == '__main__':
    export(*map(Path, sys.argv[1:]))
