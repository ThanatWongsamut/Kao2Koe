"""Private paired playback with the AI review, separate from the unrated player."""
from html import escape
from pathlib import Path
import sys
from zipfile import ZipFile

from kao2koe.benchmark import read_json
from .export import content
from .review import STYLES, ROOT, compare, panel

LABELS = ['Poor','Possible','Strong']


def notes(doc,flags):
    cards = panel()
    outcomes = compare(cards,doc)
    with ZipFile(ROOT/'source.zip') as z:
        media = content(cards,z)
    names = media['names']
    if not set(flags)<=set(names.values()):
        raise ValueError('unexpected audio flag')
    blocks = []
    for key in sorted(outcomes):
        frames,tracks = [],[]
        scores = {h:[] for h in names}
        pair = sorted((i for i,c in enumerate(cards) if c['key']==key),
                      key=lambda i: STYLES.index(cards[i]['style']))
        for i in pair:
            c = media['cards'][i]
            answer = doc['answers'][i]
            frames.append(f'<div><img alt="{c["style"]}" src="{c["image"]}">'
                          f'<p>{escape(answer["note"])}</p></div>')
            for j,h in enumerate(c['sounds']):
                mark = ' · pick' if j==answer['pick'] else ''
                scores[h].append('ABC'[j]+' / '+LABELS[answer['scores'][j]]+mark)
        for h in sorted(c['sounds'],key=names.get):
            flag = f'<p class="flag">{escape(flags[names[h]])}</p>' if names[h] in flags else ''
            tracks.append(f'<section><b>{escape(names[h])}</b>{flag}<div class="row">'
                          f'<span>{scores[h][0]}</span><span>{scores[h][1]}</span></div>'
                          f'<audio controls preload="none" src="{media["sounds"][h]}"></audio></section>')
        tag = dict(same='Same favorite',different='Different favorites',
                   one_only='Only one view has a pick',neither='No suitable pick')[outcomes[key]['outcome']]
        blocks.append(f'<article id="role{key}"><h2>{key} · {tag}</h2><p>{escape(c["line"])}</p>'
                      f'<div class="row">{"".join(frames)}</div>{"".join(tracks)}</article>')
    links = ' '.join(f'<a href="#role{k}">{k}</a>' for k in sorted(outcomes))
    return PAGE.replace('<!--LINKS-->',links).replace('<!--ARTICLES-->',''.join(blocks))


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src data:; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Kao2Koe · Private AI review</title>
<style>
body{font:16px/1.5 system-ui;color:#203831;background:#f7f4ed;width:min(94%,780px);margin:36px auto}
h1,h2{font:normal 36px Georgia,serif}h2{font-size:26px;margin-bottom:0}small,a{color:#146050;font-weight:bold}
a{padding:4px;text-decoration:none;display:inline-block}nav{position:sticky;top:0;background:#f7f4ed;z-index:1;border-bottom:1px solid #c9cec4}
article{scroll-margin-top:90px;margin-bottom:42px}.row{display:grid;grid-template-columns:1fr 1fr;gap:14px}
img,audio{display:block;width:100%;border-radius:12px}audio{height:36px}section{padding:12px;background:white;border-radius:12px;margin:10px 0}
span{padding:6px 0;font-size:14px}.flag{color:#8b351c;font-weight:600;margin:6px 0}
</style>
<small>KAO2KOE / M3.9 · PRIVATE AI REVIEW</small><h1>One voice across two styles</h1>
<p>Anime on the left, realistic on the right. Letters refer to the shuffled player for each portrait. Each row plays one shared recording. A strong rating describes casting fit. Human listening and audio checks still matter, especially for Thai.</p>
<nav><!--LINKS--></nav><!--ARTICLES-->
<script>document.addEventListener('play',e=>{for(const a of document.querySelectorAll('audio'))if(a!==e.target)a.pause()},true)</script></html>"""


if __name__=='__main__':
    with Path(sys.argv[1]).open('x') as out:
        out.write(notes(read_json(ROOT/'review.json'),read_json(ROOT/'flags.json')))
