"""Export an offline viewer, originals and private review notes."""
from html import escape
import hashlib
import json
from pathlib import Path
import sys
import zipfile

from PIL import Image, ImageDraw

from ..m3_3_portraits.evaluate import require
from ..m3_4_cast.selection import passes
from ..m3_5_prompts.gallery import encode
from . import design as d, review


def gallery(images, rows, decisions):
    cards = []
    for i,(key,(age,role,face,*cues)) in enumerate(d.cast.BRIEFS.items()):
        item = decisions[key]
        ok = item['decision']=='shortlist'
        badge = {'shortlist':'Audition shortlist','portrait':'Hold · portrait',
                 'consistency':'Hold · pair consistency','retrieval':'Hold · retrieval'}[item['decision']]
        matches = ' · '.join(label+(' matched' if item[field] else ' needs review')
                             for label,field in [('Whole frame','whole'),('Center crop','center')])
        cards.append(f'<article class="{"ok" if ok else "hold"}" id="role{key}">'
                     f'<header><h2>{key} &nbsp; {age} · {role}</h2><b>{badge}</b></header>'
                     f'<p>{escape(face)}.</p><ol>'+''.join(f'<li>{escape(c)}</li>' for c in cues)+'</ol>'
                     f'<p>{escape(item["note"])}</p><p>{matches}</p><div class="grid">')
        for j,r in enumerate(rows[6*i:6*i+6]):
            f = r['file']
            chosen = f in item['files']
            label = ('Selected · ' if chosen else '') + ('Anime' if j<3 else 'Realistic') + ' · '+f[-8:-4]
            notes = ' · '.join({'Y':'Clear','P':'Partial','N':'Missing'}[v] for v in r['ratings'])
            flags = [name for flag,name in [('corner_mark','Corner mark'),('quality_failure','Quality flag')]
                     if r[flag]]
            status = ' · '.join(flags) or ('Pass' if passes(r) else 'Check cues')
            cards.append(f'<figure class="{"pick" if chosen else "alt"}">'
                         f'<img loading="lazy" alt="Brief {key} · {label}" src="{encode(images[6*i+j],"JPEG")}" tabindex="0">'
                         f'<figcaption>{label}<br><strong>{status}</strong> · {r["ratings"].count("Y")}/4'
                         f'<div class="notes">{notes}</div></figcaption></figure>')
        cards.append('</div></article>')
    page = Path(__file__).with_name('gallery.html').read_text()
    n = sum(p['decision']=='shortlist' for p in decisions.values())
    summary = f'<strong>{n} pairs shortlisted</strong> · {24-n} on hold · 144 candidates'
    return page.replace('<!--SUMMARY-->',summary).replace('<!--CARDS-->',''.join(cards))


def overview(images, rows, decisions):
    index = {r['file']:im for r,im in zip(rows,images,strict=True)}
    page = Image.new('RGB',(1120,2176),'#f6f4ee')
    draw = ImageDraw.Draw(page)
    count = sum(v['decision']=='shortlist' for v in decisions.values())
    draw.text((26,18),'Kao2Koe   /   M3.8     Character pairs',fill='#173c36',font_size=34)
    draw.text((28,66),f'PRIVATE REVIEW      /      Anime left, realistic right      /      {count} shortlisted for auditions      /      {24-count} on hold',
              fill='#3f5950',font_size=19)
    for i,key in enumerate(d.cast.BRIEFS):
        pair = decisions[key]
        x,y = 26+362*(i%3), 115+257*(i//3)
        ok = pair['decision']=='shortlist'
        for j,f in enumerate(pair['files']):
            page.paste(index[f].resize((170,213),Image.Resampling.LANCZOS),(x+172*j,y))
        draw.text((x,y+220),key+'    '+('Shortlist' if ok else 'Hold'),
                  fill='#165446' if ok else '#95481e',font_size=18)
    return page


def export(root, name):
    pics, hashes, runtime = review.load(root)
    rows = review.ratings(root,hashes)
    decisions = json.loads((root/'m3.8/decisions.json').read_text())
    review.validate_pairs(rows,decisions)
    with Path(str(name)+'.html').open('x', encoding='utf8') as out:
        out.write(gallery(pics,rows,decisions))
    with Path(str(name)+'-overview.png').open('xb') as out:
        overview(pics,rows,decisions).save(out,'PNG')
    with zipfile.ZipFile(str(name)+'.zip','x') as out:
        out.writestr('provenance.json',json.dumps(dict(plan=d.plan(),**runtime,
                    use='Private visual review only. No voice or training approval.'),indent=2))
        for f in ['decisions.json','review.json']:
            out.write(root/'m3.8'/f,f)
        for job in d.candidates():
            f,src = job['file'],job['source_file']
            decision = decisions[job['brief']]
            kind = 'alternates'
            if f in decision['files']:
                kind = 'shortlist' if decision['decision']=='shortlist' else 'hold'
            with zipfile.ZipFile(root/job['source']/(src[:-9]+'.zip')) as panel:
                raw = panel.read(src)
                require(hashlib.sha256(raw).hexdigest()==hashes[f],'changed file')
                out.writestr(kind+'/'+f,raw)


if __name__=='__main__':
    export(*map(Path,sys.argv[1:]))
