"""Build private, offline outputs. Never put image bytes in the public results."""
import base64
from html import escape
import json
from pathlib import Path
import sys
import zipfile
from experiments.m3_3_portraits.evaluate import unpack
from . import design as d
from .selection import load_review, pairs, passes, select


def gallery(root, target):
    panels, _ = unpack(root, d)
    rows = load_review(root)['records']
    selected = select(rows)
    files = {r['file'] for r in selected}
    cards = []
    for i,(key,(age, role, face, *cues)) in enumerate(d.BRIEFS.items()):
        ok = all(map(passes, selected[2*i:2*i+2]))
        badge = 'Both pass' if ok else 'Review needed'
        cards.append(f'<article class="{"ok" if ok else "hold"}" id="role{key}">'
                     f'<header><h2>{key} &nbsp; {age} · {role}</h2><b>{badge}</b></header>'
                     f'<p>{escape(face)}.</p><ol>'+''.join(f'<li>{escape(c)}</li>' for c in cues)+'</ol>'
                     '<div class="grid">')
        for j,style in enumerate(d.STYLES):
            with zipfile.ZipFile(root/f'{key}-{style}.zip') as src:
                for r in rows[i*6+j*3:i*6+j*3+3]:
                    chosen = r['file'] in files
                    raw = base64.b64encode(src.read(r['file'])).decode()
                    name = style.title()+' · '+r['file'][-8:-4]
                    notes = [{'Y':'clear', 'P':'partial', 'N':'missing'}[g] for g in r['ratings']]
                    flags = []
                    if r['corner_mark']:
                        flags.append('Corner mark')
                    if r['quality_failure']:
                        flags.append('Quality flag')
                    flag = ' · '.join(flags) or ('Pass' if passes(r) else 'Check cues')
                    label = ('Selected · ' if chosen else '') + name
                    cards.append(f'<figure class="{"pick" if chosen else "alt"}">'
                                 f'<img loading="lazy" alt="Brief {key} · {label}" src="data:image/png;base64,{raw}" tabindex="0">'
                                 f'<figcaption>{label}<br><strong>{flag}</strong> · {r["ratings"].count("Y")}/4'
                                 f'<div class="notes">{" · ".join(notes)}<br>{escape(r.get("comment",""))}</div>'
                                 '</figcaption></figure>')
        cards.append('</div></article>')
    page = Path(__file__).with_name('gallery.html').read_text()
    stats = pairs(selected)
    passed = stats['passing_pairs']
    summary = (f'<strong>{passed} pairs pass both styles</strong> · '
               f'{stats["pairs"]-passed} pairs need review · '
               f'{stats["passed"]}/{len(selected)} selected portraits pass individually')
    target.write_text(page.replace('<!--SUMMARY-->', summary).replace('<!--CARDS-->', ''.join(cards)),
                      encoding='utf8')


def archive(root, destination):
    panels, _ = unpack(root, d)
    review = load_review(root)
    rows = review['records']
    chosen = select(rows)
    provenance = dict(plan=d.plan(), panels=panels, selected=chosen, reviewer=review['reviewer'],
                      purpose='Private feasibility and visual review. No training or distribution approval.',
                      source='Project-authored adult fictional characters. No visual or audio inputs.',
                      terms=f'https://huggingface.co/{d.MODEL}/blob/{d.REVISION}/LICENSE')
    with zipfile.ZipFile(destination, 'x') as z:
        z.writestr('provenance.json', json.dumps(provenance, indent=2))
        z.write(root/'review.json', 'review.json')
        for i in range(0, len(chosen), 2):
            pair = chosen[i:i+2]
            status = 'pass' if all(map(passes, pair)) else 'review'
            for r in pair:
                filename = r['file']
                with zipfile.ZipFile(root/(filename[:-9]+'.zip')) as panel:
                    z.writestr(status+'/'+filename, panel.read(filename))


if __name__ == '__main__':
    folder, output = map(Path, sys.argv[1:])
    gallery(folder, Path(str(output)+'.html'))
    archive(folder, Path(str(output)+'.zip'))
