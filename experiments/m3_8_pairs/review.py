"""Validate the three private sources, assemble the cast, and prepare visual review."""
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image
from ..m3_3_portraits.evaluate import require, unpack
from ..m3_4_cast import selection
from ..m3_5_prompts.review import patch, sheet
from . import design as d


def source(root, label, spec):
    panels, pics = unpack(root/label,spec)
    expected = {j['source_file']:j for j in d.candidates() if j['source']==label}
    images, hashes = {}, {}
    records = [r for panel in panels for r in panel['images']]
    for j,pic,row in zip(spec.jobs(),pics,records,strict=True):
        if j['file'] in expected:
            item = expected[j['file']]
            require(d.signature(j)==d.signature(item),'incorrect prompts or seed')
            images[item['file']] = pic
            hashes[item['file']] = row['sha256']
    require(len(images)==len(expected),'missing files')
    return images, hashes, panels


def load(root):
    images, hashes, runtimes = {}, {}, {}
    for name,spec in (('m3.6',d.photo),('m3.7',d.tv),('m3.8',d)):
        pics, digests, panels = source(root,name,spec)
        images.update(pics)
        hashes.update(digests)
        runtimes[name] = {k:panels[0][k] for k in ('gpu','cpu_blocks','python','packages','dtype','weights')}
    require(all(r['dtype']=='bfloat16' and r['weights']==runtimes['m3.6']['weights']
                for r in runtimes.values()),'precision or weights differ')
    names = [j['file'] for j in d.candidates()]
    require(len(names)==len(images)==len({hashlib.sha256(im.tobytes()).digest()
                                         for im in images.values()})==144,'incomplete or duplicated cast')
    return [images[n] for n in names], hashes, dict(runtime=runtimes, new_batches=len(panels),
                new_generation_seconds=round(sum(p['seconds'] for p in panels),2))


def prepare(root):
    images, hashes, _ = load(root)
    folder = root/'m3.8'
    for i,key in enumerate(d.cast.BRIEFS):
        group = images[i*6:i*6+6]
        labels = [f'{key}   {style}   {seed}' for style in d.cast.STYLES for seed in d.SEEDS]
        sheet([pic.resize((308,385),Image.Resampling.LANCZOS) for pic in group],
              labels,308,385,3).save(folder/f'{key}.png')
    for i in range(0,len(images),24):
        sheet([patch(pic) for pic in images[i:i+24]], range(i+1,i+25),
              192,192,6).save(folder/f'corners-{i//24+1}.png')
    form = dict(plan=d.fingerprint(d.plan()), reviewer='', hashes=hashes,
                records=[dict(file=j['file'],ratings='',quality_failure=None,corner_mark=None)
                         for j in d.candidates()])
    with (folder/'review.json').open('x') as out:
        json.dump(form,out,indent=2)


def ratings(root, hashes):
    data = json.loads((root/'m3.8/review.json').read_text())
    require(data['plan']==d.fingerprint(d.plan()) and data['hashes']==hashes,'review source mismatch')
    require(data['reviewer'].strip(),'missing reviewer')
    selection.validate(data['records'])
    return data['records']


def pair_form(rows):
    chosen = selection.select(rows)
    return {key:dict(files=[r['file'] for r in chosen[2*i:2*i+2]],coherent=None,note='')
            for i,key in enumerate(d.cast.BRIEFS)}


def prepare_pairs(root):
    images, hashes, _ = load(root)
    rows = ratings(root,hashes)
    pairs = pair_form(rows)
    index = {r['file']:im for r,im in zip(rows,images,strict=True)}
    for i in range(0,len(pairs),4):
        keys = list(pairs)[i:i+4]
        files = [f for key in keys for f in pairs[key]['files']]
        sheet([index[f].resize((296,370),Image.Resampling.LANCZOS) for f in files],
              files,296,370,4).save(root/f'm3.8/pairs-{i//4+1}.png')
    with (root/'m3.8/pairs.json').open('x') as out:
        json.dump(pairs,out,indent=2)


def validate_pairs(rows, pairs):
    expected = pair_form(rows)
    require(set(pairs)==set(expected),'missing characters')
    for key,pair in pairs.items():
        require(pair['files']==expected[key]['files'],'selection changed')
        require(type(pair['coherent']) is bool and pair['note'].strip(),'incomplete pair review')


if __name__=='__main__':
    {'candidates':prepare,'pairs':prepare_pairs}[sys.argv[1]](Path(sys.argv[2]))
