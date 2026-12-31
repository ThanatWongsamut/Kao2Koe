"""Validate paired panels and build a private, offline visual comparison."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

from PIL import Image
from ..m3_3_portraits.evaluate import require, unpack
from ..m3_5_prompts.gallery import encode
from ..m3_5_prompts.review import sheet
from . import design as d


def load(old, new):
    """Validate both complete runs and retain only the matched anime cases."""
    older, images = unpack(old, d.baseline)
    expected = {j['file'] for j in d.baseline.jobs() if j['style']=='anime'}
    before = {j['file']:pic for j,pic in zip(d.baseline.jobs(),images,strict=True)
              if j['file'] in expected}
    del images
    jobs = d.jobs()
    require(len(jobs)==len(expected) and {j['control'] for j in jobs}==expected, 'unmatched panels')
    newer, images = unpack(new, d)
    after = {j['file']:pic for j,pic in zip(jobs,images,strict=True)}
    fields = ('gpu','dtype','packages','python','cpu_blocks','weights')
    require(newer[0]['dtype']==older[0]['dtype']=='bfloat16', 'precision changed')
    meta = dict(plan=d.fingerprint(d.plan()), baseline=d.plan()['baseline'],
                briefs=len({j['key'] for j in jobs}), prompts=len(newer), pairs=len(jobs),
                seeds=d.SEEDS, pairs_by_arm=dict(Counter(j['arm'] for j in jobs)),
                runtime={k:newer[0][k] for k in fields},
                runtime_differences=[k for k in fields if newer[0][k]!=older[0][k]],
                generation_seconds=round(sum(p['seconds'] for p in newer),2))
    return before | after, meta


def panels():
    original = {j['file']:j for j in d.baseline.jobs()}
    result = []
    jobs = d.jobs()
    for i in range(0,len(jobs),3):
        j = jobs[i]
        old = original[j['control']]
        result.append(dict(key=j['key'], arm=j['arm'], cues=d.baseline.prior.base.BRIEFS[j['key']][3:],
                           prompts=[[r['prompt'],r['negative']] for r in (old,j)],
                           pairs=[[r['control'],r['file']] for r in jobs[i:i+3]]))
    return result


def sheets(images, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for i, panel in enumerate(panels(),1):
        tiles, labels = [], []
        for k, name in enumerate(('M3.6','M3.7')):
            for seed, pair in zip(d.SEEDS,panel['pairs'],strict=True):
                tiles.append(images[pair[k]].resize((336,420),Image.Resampling.LANCZOS))
                labels.append(f"{name}   {panel['key']}   {panel['arm']}   {seed}")
        sheet(tiles, labels, 336, 420, 3).save(folder/f'{i:02}.png')


def archive(old, new, path):
    pairs = panels()
    with zipfile.ZipFile(path,'x') as out:
        out.writestr('pairs.json',json.dumps(pairs,indent=2,ensure_ascii=False))
        for k, (folder, spec) in enumerate(((old,d.baseline),(new,d))):
            label = ('M3.6','M3.7')[k]
            for panel in pairs:
                files = [pair[k] for pair in panel['pairs']]
                code = files[0][:-9]
                with zipfile.ZipFile(folder/(code+'.zip')) as src:
                    manifest = json.loads(src.read('manifest.json'))
                    require(manifest['plan']==spec.fingerprint(spec.plan()),'incorrect plan')
                    for item,f in zip(manifest['images'],files,strict=True):
                        png = src.read(f)
                        require(f==item['file'] and hashlib.sha256(png).hexdigest()==item['sha256'],
                                'image mismatch')
                        out.writestr(label+'/'+f,png)
                    out.writestr(label+'/'+code+'.json',json.dumps(manifest,indent=2))


def gallery(images, path):
    data = dict(seeds=d.SEEDS, panels=panels(), images={f:encode(pic,'JPEG') for f,pic in images.items()})
    html = Path(__file__).with_name('gallery.html').read_text()
    with path.open('x', encoding='utf8') as out:
        out.write(html.replace('/*DATA*/', json.dumps(data,ensure_ascii=False).replace('<',r'\u003c')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('old',type=Path)
    parser.add_argument('new',type=Path)
    parser.add_argument('--sheets',type=Path)
    parser.add_argument('--export',type=Path,help='Base path for a new private .html and .zip')
    args = parser.parse_args()
    pictures, result = load(args.old, args.new)
    if args.sheets:
        sheets(pictures, args.sheets)
    if args.export:
        gallery(pictures, Path(str(args.export)+'.html'))
        archive(args.old,args.new,Path(str(args.export)+'.zip'))
    print(json.dumps(result,indent=2))
