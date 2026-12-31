"""Build a standalone, private audio review and a ZIP of lossless masters."""
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image
from kao2koe.previews import pcm_previews
from .review import SCHEMA, panel, ROOT, VOX


def portrait(blob):
    out = BytesIO()
    with Image.open(BytesIO(blob)) as image:
        image.save(out,'JPEG',quality=92)
    return 'data:image/jpeg;base64,' + b64encode(out.getvalue()).decode()


def content(cards,archive):
    sounds, screens = {}, []
    for c in cards:
        group = c['rows']
        if group[0]['sha256'] not in sounds:
            previews = pcm_previews([ROOT/'audio'/r['file'] for r in group])
            for r,preview in zip(group,previews,strict=True):
                sounds[r['sha256']] = preview
        pic = portrait(archive.read('shortlist/'+c['portrait']['file']))
        screens.append(dict(token=c['token'],key=c['key'],style=c['style'],image=pic,
                            sounds=[r['sha256'] for r in group],lang=group[0]['language'],line=group[0]['line']))
    return dict(schema=SCHEMA,cards=screens,sounds=sounds,
                names={r['sha256']:r['file'] for c in cards for r in c['rows']})


def export(base):
    cards = panel()
    with ZipFile(ROOT/'source.zip') as archive:
        data = content(cards,archive)
    template = Path(__file__).with_name('review.html').read_text()
    with Path(str(base)+'.html').open('x') as f:
        f.write(template.replace('/*CONTENT*/',json.dumps(data,ensure_ascii=False).replace('<','\\u003c')))
    with ZipFile(Path(str(base)+'.zip'),'x') as z:
        index = dict(model=VOX,scope='Synthetic private auditions only',roles={})
        for card in cards[:12]:
            group = sorted(card['rows'],key=lambda r:r['rank'])
            key = card['key']
            index['roles'][key] = dict(images=[c['portrait'] for c in cards if c['key']==key],
                takes=[{k:r[k] for k in ('file','seed','prompt','language','sha256','seconds','rank',
                                          'medium_edits','small_edits','technical_flag')} for r in group])
            for r in group:
                z.write(ROOT/'audio'/r['file'],key+'/'+r['file'])
        z.writestr('index.json',json.dumps(index,ensure_ascii=False,indent=2))


if __name__=='__main__':
    export(Path(sys.argv[1]))
