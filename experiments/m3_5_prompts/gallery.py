"""Export a private, offline paired viewer and a reproducible archive of original files."""
import base64
import io
import json
from pathlib import Path
import sys
import zipfile
from . import design as d
from .review import decode, load


def encode(image, fmt):
    buf = io.BytesIO()
    image.save(buf, fmt, quality=92)
    return f'data:image/{fmt.lower()};base64,'+base64.b64encode(buf.getvalue()).decode()


def export(old, new, name):
    images, (before, after) = load(old, new)
    form = json.loads((new/'blind/review.json').read_text())
    rows = decode(form)
    pictures = {}
    for f, pic in images.items():
        pictures[f] = dict(view=encode(pic.resize((512,640)), 'JPEG'),
                           patch=encode(pic.crop((672,912,768,960)), 'PNG'), score=rows.get(f))
    panels = []
    for arm,key,style in d.panels():
        positive, negative = d.prompts(arm,key,style)
        panels.append(dict(arm=arm,key=key,style=style, cues=d.base.BRIEFS[key][3:],
                           before=[d.base.prompt(key,style), d.NEGATIVE], after=[positive,negative]))
    data = json.dumps(dict(images=pictures, panels=panels, seeds=d.SEEDS), ensure_ascii=False)
    html = Path(__file__).with_name('gallery.html').read_text()
    Path(str(name)+'.html').write_text(html.replace('/*DATA*/',data.replace('<',r'\u003c')),encoding='utf8')
    with zipfile.ZipFile(str(name)+'.zip', 'x') as out:
        provenance = dict(plan=d.plan(), controls=d.base.plan(), reviewer=form['reviewer'],
                          purpose='Private prompt comparison only. No training or distribution approval.',
                          license=f'https://huggingface.co/{d.MODEL}/blob/{d.REVISION}/LICENSE')
        out.writestr('provenance.json',json.dumps(provenance,indent=2))
        out.writestr('ratings.json',json.dumps(rows,indent=2))
        for folder, panels, prefix in [(old,before,'M3.4'),(new,after,'M3.5')]:
            for panel in panels:
                first = panel['images'][0]['file']
                if first not in images:
                    continue
                with zipfile.ZipFile(folder/(first[:-9]+'.zip')) as src:
                    for record in panel['images']:
                        f = record['file']
                        out.writestr(prefix+'/'+f,src.read(f))
                out.writestr(prefix+'/'+first[:-9]+'.json',json.dumps(panel,indent=2))


if __name__ == '__main__':
    export(*map(Path, sys.argv[1:]))
