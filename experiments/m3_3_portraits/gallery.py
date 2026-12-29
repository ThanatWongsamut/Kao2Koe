"""Private offline gallery, all original PNG bytes embedded without recompression."""
import base64
from html import escape
import json
from pathlib import Path
import sys
import zipfile

from . import pilot as p
from .evaluate import unpack

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Kao2Koe · Portrait study</title>
<style>
*{box-sizing:border-box}body{background:#f4f3ed;color:#1e302e;font:16px/1.5 system-ui;margin:0}
main,nav{max-width:1160px;margin:auto;padding:20px}h1,h2{font:normal clamp(30px,4.2vw,54px)/1.12 Georgia,serif;margin:.3em 0}
h2{font-size:32px}p{max-width:810px}nav{display:flex;gap:8px;align-items:center;flex-wrap:wrap;
position:sticky;top:0;background:#f4f3edee;border-bottom:1px solid #ccd1c6;z-index:1}
button,a{font:inherit;cursor:pointer;color:inherit;border:1px solid #b5c1b7;padding:5px 11px;background:transparent;
border-radius:24px;text-decoration:none}button[aria-pressed=true],a:hover{background:#1b5047;color:white}
.eyebrow,figcaption{font-size:12px;letter-spacing:.1em;text-transform:uppercase;color:#38645b}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
article{padding:14px 0 32px;scroll-margin-top:120px;border-top:1px solid #becac0}
figure{margin:0;min-width:0}.notes{display:none;font-size:14px;margin:0 0 12px;overflow-wrap:anywhere}
body.show .notes{display:block}.warning{color:#9b4117}figcaption{margin:5px 0 14px}img{width:100%;display:block;cursor:zoom-in;border-radius:7px}
dialog{padding:8px;border:none;background:#f4f3ed;border-radius:10px;max-width:98vw}
dialog::backdrop{background:#061513db}dialog img{width:auto;max-width:92vw;max-height:83vh;cursor:zoom-out}
#caption{padding:8px}dialog button{margin-left:6px}
body[data-view=seed] .grid{grid-template-columns:repeat(2,1fr)}
body[data-view=seed] figure{order:var(--seed)}
@media(max-width:550px){nav,main{padding:10px}.grid{gap:5px}figcaption{font-size:10px;letter-spacing:0}}
</style>
<main><div class="eyebrow">Kao2Koe / M3.3 · Private study</div>
<h1>Four characters, two styles</h1><p>24 original synthetic Qwen-Image portraits. Compare each brief across seeds or put matching seeds side by side. Open any portrait to inspect it.</p>
<nav><button aria-pressed="true" data-mode="style">By style</button><button aria-pressed="false" data-mode="seed">By seed</button>
REVIEW_BUTTON<a href="#b01">01</a><a href="#b02">02</a><a href="#b03">03</a><a href="#b04">04</a></nav>
PANELS
</main><dialog><img alt=""><div id="caption"></div><button>Close</button></dialog>
<script>
const dialog=document.querySelector('dialog'),zoom=dialog.querySelector('img');
const notes=document.getElementById('notes');
if(notes)notes.onclick=()=>notes.setAttribute('aria-pressed',document.body.classList.toggle('show'));
for(const b of document.querySelectorAll('[data-mode]'))b.onclick=()=>{
 document.body.dataset.view=b.dataset.mode;
 for(const el of document.querySelectorAll('[data-mode]'))el.setAttribute('aria-pressed',el===b)
}
for(const im of document.querySelectorAll('figure img')){
 im.onclick=()=>{zoom.src=im.src;zoom.alt=im.alt;document.getElementById('caption').textContent=im.alt;dialog.showModal()};
 im.onkeydown=e=>{if(e.key==='Enter')im.click()}
}
dialog.onclick=()=>dialog.close()
</script></html>"""


def annotation(row):
    ratings = row['cues']
    lines = [f"{list(ratings.values()).count('Y')}/4 cues clear"]
    if row['corner_mark']:
        lines.append('<strong class="warning">Possible corner mark</strong>')
    for name, grade in ratings.items():
        if grade != 'Y':
            lines.append(escape(name.capitalize()) + ' · ' + {'P': 'partial', 'N': 'unclear or missing'}[grade])
    lines.append(escape(row['comment']))
    return '<div class="notes">'+'<br>'.join(lines)+'</div>'


def build(root, destination, review=None):
    panels, _ = unpack(root)
    button = ''
    rows = {}
    if review:
        records = json.loads(review.read_text())['records']
        if [r['file'] for r in records] != [r['file'] for r in p.jobs()]:
            raise ValueError('review must follow the pilot order')
        rows = {r['file']: r for r in records}
        button = '<button id="notes" aria-pressed="false">AI review notes</button>'
    body = []
    for i, (key, (brief, _)) in enumerate(p.BRIEFS.items()):
        body.append(f'<article id="b{key}"><h2>Brief {key}</h2><p>{escape(brief)}</p><div class="grid">')
        for j, style in enumerate(p.STYLES):
            with zipfile.ZipFile(root / f'{key}-{style}.zip') as z:
                for k, item in enumerate(panels[i*2+j]['images']):
                    url = 'data:image/png;base64,'+base64.b64encode(z.read(item['file'])).decode()
                    label = f'{style.title()} · {p.SEEDS[k]}'
                    note = annotation(rows[item['file']]) if rows else ''
                    body.append(f'<figure style="--seed:{k}"><img src="{url}" tabindex="0" alt="Brief {key} · {label}">'
                                f'<figcaption>{label}</figcaption>{note}</figure>')
        body.append('</div></article>')
    destination.write_text(PAGE.replace('REVIEW_BUTTON', button).replace('PANELS', ''.join(body)), encoding='utf-8')


if __name__ == '__main__':
    build(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
