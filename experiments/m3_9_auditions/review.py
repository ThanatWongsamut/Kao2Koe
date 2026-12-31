"""Counterbalanced, single-portrait review and paired outcomes for the M3.9 pilot."""
from hashlib import sha256
from pathlib import Path
from random import Random
import sys

from kao2koe.benchmark import read_json, save_json
from kao2koe.auditions import verified_wav
from kao2koe.preprocess import require
from .run import ROOT, checked, VOX

SCHEMA = 'kao2koe.private39.v1'
STYLES = ('anime','realistic')


def schedule(keys):
    """Six of each style first, 11 intervening portraits, all voices change position."""
    keys = sorted(keys)
    require(len(set(keys))==len(keys)==12, 'expected twelve roles')
    rng = Random(39039)
    rng.shuffle(keys)
    first = [0,1]*6
    rng.shuffle(first)
    rounds = [[],[]]
    for key,style in zip(keys,first,strict=True):
        order = [0,1,2]
        rng.shuffle(order)
        shift = rng.choice([1,2])
        rounds[0].append((key, STYLES[style], order))
        rounds[1].append((key, STYLES[1-style], order[shift:]+order[:shift]))
    return rounds[0]+rounds[1]


def panel():
    spec = checked()
    source = read_json(ROOT/'candidates.json')
    groups = {}
    for k in spec['images']:
        rows = [r for r in source['candidates'] if r['character']==k]
        require([r['rank'] for r in rows]==[1,2,3],'incomplete trio')
        for r in rows:
            require(any(all(r[f]==v for f,v in j.items()) for j in spec['jobs']),'unknown take')
            require(verified_wav(ROOT,r['clip'])[1]['sha256']==r['sha256'],'audio changed')
        groups[k] = rows
    require(len({r['sha256'] for rows in groups.values() for r in rows})==36,'duplicate audio')
    cards = []
    for k,style,order in schedule(groups):
        portrait = spec['images'][k][style]
        rows = [groups[k][i] for i in order]
        token = sha256((portrait['sha256']+''.join(r['sha256'] for r in rows)).encode()).hexdigest()
        cards.append(dict(key=k,style=style,portrait=portrait,token=token,rows=rows))
    return cards


def decision(card,answer):
    require(card['token']==answer['token'],'wrong portrait or audio order')
    scores = answer['scores']
    require(isinstance(scores,list) and len(scores)==3
            and all(type(n) is int and n in (0,1,2) for n in scores),'invalid scores')
    pick = answer['pick']
    require(type(pick) is int and (pick==-1 if not max(scores)
            else 0<=pick<3 and scores[pick]==max(scores)),'pick a highest-rated candidate')
    hashes = [r['sha256'] for r in card['rows']]
    return dict(scores=dict(zip(hashes,scores,strict=True)),pick=None if pick==-1 else hashes[pick])


def compare(cards,doc):
    require(doc['schema']==SCHEMA and len(cards)==len(doc['answers'])==24,'incomplete review')
    groups = {}
    for card,answer in zip(cards,doc['answers'],strict=True):
        views = groups.setdefault(card['key'],{})
        require(card['style'] not in views,'duplicate portrait')
        views[card['style']] = decision(card,answer)
    require(len(groups)==12,'wrong cohort')
    rows = {}
    for key,views in groups.items():
        one,two = [views[s] for s in STYLES]
        require(one['scores'].keys()==two['scores'].keys(),'trio changed across portraits')
        common = [min(score,two['scores'][h]) for h,score in one['scores'].items()]
        a,b = one['pick'],two['pick']
        outcome = ('neither' if a is None and b is None else 'one_only' if None in (a,b)
                   else 'same' if a==b else 'different')
        rows[key] = dict(outcome=outcome,shared=max(common),strong_both=common.count(2),
                         same_strong=outcome=='same' and one['scores'][a]==two['scores'][b]==2)
    return rows


def aggregate(rows):
    data = list(rows.values())
    return dict(pairs=len(data),**{name:sum(r['outcome']==name for r in data)
                for name in ('same','different','one_only','neither')},
                same_strong=sum(r['same_strong'] for r in data),
                any_shared=sum(r['shared']>=1 for r in data),
                any_strong_shared=sum(r['shared']==2 for r in data),
                strong_shared_recordings=sum(r['strong_both'] for r in data))


def directions(cards,doc):
    counts = {style:[0,0,0] for style in STYLES}
    for card,answer in zip(cards,doc['answers'],strict=True):
        if answer['pick']>=0:
            rank = card['rows'][answer['pick']]['rank']
            counts[card['style']][rank-1] += 1
    return counts


if __name__=='__main__':
    cards = panel()
    if sys.argv[1]=='form':
        save_json(ROOT/'review.json',dict(schema=SCHEMA,answers=[
            dict(token=c['token'],scores=[None]*3,pick=None) for c in cards]))
    elif sys.argv[1]=='score':
        doc = read_json(Path(sys.argv[2]))
        rows = compare(cards,doc)
        summary = dict(model=VOX,review=aggregate(rows),picks_by_direction=directions(cards,doc),
                       audio=read_json(ROOT/'summary.json'))
        summary['by_language'] = {lang:aggregate({c['key']:rows[c['key']] for c in cards[:12]
                                  if c['rows'][0]['language']==lang}) for lang in ('th','en','ja')}
        import json
        print(json.dumps(summary,indent=2))
    else:
        raise ValueError('expected form or score')
