"""Local shuffled review forms. Never publish the key, ratings or sheets."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFilter
from ..m3_3_portraits.evaluate import unpack, require
from . import design as d


def load(old, new):
    images, meta = {}, []
    controls = {j['control'] for j in d.jobs()}
    for folder, spec in [(old, d.base), (new, d)]:
        panels, pics = unpack(folder, spec)
        for job, pic in zip(spec.jobs(), pics, strict=True):
            if spec == d or job['file'] in controls:
                images[job['file']] = pic
        meta.append(panels)
    return images, meta


def ordered(files, label):
    return sorted(files, key=lambda f: hashlib.sha256((label+f).encode()).digest())


def layout():
    groups = defaultdict(set)
    for job in d.jobs():
        if job['arm'] == 'replay':
            continue
        group = groups[job['key'],job['style']]
        group.update([job['control'],job['file']])
    corners = ordered(set.union(*groups.values()), 'patch35')
    views = {f'{key}-{style}': ordered(files, 'view35') for (key,style),files in sorted(groups.items())}
    return corners, views


def patch(pic):
    raw = pic.crop((d.WIDTH-96, d.HEIGHT-48, d.WIDTH, d.HEIGHT))
    # A fixed residual contrast aid below each unaltered crop.
    import numpy as np
    lum = raw.convert('L')
    contrast = 128 + 10*(np.asarray(lum, dtype=float) - np.asarray(lum.filter(ImageFilter.GaussianBlur(3))))
    out = Image.new('RGB', (192,192))
    out.paste(raw.resize((192,96)))
    out.paste(Image.fromarray(contrast.clip(0,255).astype('uint8')).resize((192,96)),(0,96))
    return out


def sheet(tiles, labels, width, height, cols):
    page = Image.new('RGB', ((width+4)*cols, (height+21)*((len(labels)+cols-1)//cols)), '#e1e0de')
    draw = ImageDraw.Draw(page)
    for i, (tile, label) in enumerate(zip(tiles, labels, strict=True)):
        x = i%cols * (width+4)
        y = i//cols * (height+21)
        draw.text((x+3,y+2), str(label), fill='black', font_size=14)
        page.paste(tile, (x, y+19))
    return page


def prepare(old, new):
    images, _ = load(old, new)
    write_sheets(images, new/'blind', d.fingerprint(d.plan()), *layout())


def write_sheets(images, folder, plan, corners, views):
    folder.mkdir(exist_ok=True)
    for i in range(0,len(corners),30):
        files = corners[i:i+30]
        tile = [patch(images[f]) for f in files]
        sheet(tile, range(i+1,i+len(files)+1),192,192,6).save(folder/f'patch-{i//30+1}.png')
    for group, files in views.items():
        tile = [images[f].resize((264,330),Image.Resampling.LANCZOS) for f in files]
        sheet(tile, range(1,len(files)+1),264,330,5 if len(files)>9 else 3).save(folder/f'{group}.png')
    form = dict(plan=plan, reviewer='', marks=['']*len(corners),
                views={k:[dict(cues='', quality_failure=None) for f in v] for k,v in views.items()})
    with (folder/'review.json').open('x') as out:
        json.dump(form,out,indent=2)


def decode(form):
    return decode_sheets(form, d.fingerprint(d.plan()), *layout())


def decode_sheets(form, plan, corners, views):
    require(form['plan']==plan and form['reviewer'].strip(), 'wrong plan or missing reviewer')
    require(len(form['marks'])==len(corners) and set(form['marks']) <= {'Y','N','?'}, 'incomplete marks')
    marks = dict(zip(corners, form['marks'], strict=True))
    require(set(form['views'])==set(views), 'missing groups')
    rows = {}
    for key, names in views.items():
        for name, row in zip(names, form['views'][key], strict=True):
            require(isinstance(row['cues'],str) and len(row['cues'])==4 and not set(row['cues'])-set('YPN'),
                    'four cue ratings required')
            require(type(row['quality_failure']) is bool, 'quality flag required')
            rows[name] = dict(ratings=row['cues'], quality_failure=row['quality_failure'],
                              corner_mark=marks[name]!='N', uncertain=marks[name]=='?')
    return rows


if __name__ == '__main__':
    prepare(*map(Path, sys.argv[1:]))
