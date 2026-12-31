"""Produce a self-contained private viewer of every matched case."""
import json
from pathlib import Path
import sys
from ..m3_5_prompts.gallery import encode
from . import design as d, evaluate, review


def export(controls, old, new, name):
    rows = evaluate.ratings(old, new)
    pictures = {}

    def add(images):
        for f, pic in images.items():
            if f in rows:
                pictures[f] = dict(view=encode(pic.resize((512,640)), 'JPEG'),
                                   patch=encode(pic.crop((672,912,768,960)), 'PNG'), score=rows[f])

    add(review.prior.load(controls, old)[0])
    add(review.load(new)[0])
    if set(pictures) != set(rows):
        raise ValueError('missing portraits')
    panels = [dict(arm=j['arm'], key=j['key'], style=j['style'], prefix=j['control'][:-8],
                   cues=d.prior.base.BRIEFS[j['key']][3:], prompt=j['prompt'], negative=j['negative'])
              for j in d.jobs()[::3]]
    data = json.dumps(dict(images=pictures, panels=panels, seeds=d.SEEDS), ensure_ascii=False)
    html = Path(__file__).with_name('gallery.html').read_text()
    with name.open('x', encoding='utf8') as out:
        out.write(html.replace('/*DATA*/',data.replace('<',r'\u003c')))


if __name__ == '__main__':
    export(*map(Path, sys.argv[1:]))
