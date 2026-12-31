"""Private M3.9 auditions. Pair membership comes only from the frozen M3.8 review."""
from pathlib import Path
import sys
from zipfile import ZipFile
from hashlib import sha256

from kao2koe import auditions as a
from kao2koe.benchmark import read_json
from kao2koe.descriptions import BANK, VOX, prompts
from kao2koe.pilot import digest
from kao2koe.preprocess import require
from ..m3_8_pairs import design as d

ROOT = Path('runs/m3.9')
LANGUAGES = 'th ja en th en ja en ja th ja th en'.split()
DELIVERIES = (
    'A low, resonant voice with a textured edge and slow deliberate phrasing.',
    'An even conversational pitch with clear vowels, an intimate natural speaking voice.',
    'A lighter, brighter voice with crisp articulation and quick expressive phrasing.',
)


def plan(archive, grant):
    require(grant['scope']=='private_m39_auditions' and grant['evidence'].strip()
            and grant['archive']==digest(archive), 'missing private run authorization')
    with ZipFile(archive) as z:
        import json
        decisions = json.loads(z.read('decisions.json'))
        review = json.loads(z.read('review.json'))
        require(review['plan']==d.fingerprint(d.plan()) and set(decisions)==set(d.cast.BRIEFS),
                'wrong visual review')
        keys = [k for k in d.cast.BRIEFS if decisions[k]['decision']=='shortlist' and decisions[k]['center']]
        require(len(keys)==12, 'expected the strict subset')
        images = {}
        for k in keys:
            pair = decisions[k]
            require(all(pair[x] is True for x in ('center','whole','coherent','visual')), 'failed pair')
            images[k] = {}
            for name,style in zip(pair['files'],d.cast.STYLES,strict=True):
                require(name in {f'{k}-{style}-{seed}.png' for seed in d.SEEDS},'unexpected portrait')
                h = sha256(z.read('shortlist/'+name)).hexdigest()
                require(review['hashes'][name]==h,'changed image')
                images[k][style] = dict(file=name,sha256=h)
    return dict(archive=grant['archive'],images=images,model=VOX,jobs=jobs(keys))


def jobs(keys):
    lines = read_json(BANK)['lines']
    rows = []
    for i,(key,lang) in enumerate(zip(keys,LANGUAGES,strict=True)):
        age,role,expression,*_ = d.cast.BRIEFS[key]
        mood = expression.split(', ')[-1]
        age_cue = ('a seasoned senior voice with gently weathered resonance' if age>=60
                   else 'a mature adult voice with settled resonance' if age>=40
                   else 'a clear young adult voice')
        for rank,direction in enumerate(DELIVERIES,1):
            voice = f'A {role} aged {age}, {age_cue}. Speak with a {mood}. {direction}'
            prompt = prompts(voice,lines)[lang]
            for take in range(1,4):
                rows.append(dict(character=key,language=lang,rank=rank,take=take,
                                 clip=f'v{key}_{rank}_{take}',seed=390000+i*100+rank*10+take,
                                 prompt=prompt,line=lines[lang]))
    return rows


def checked():
    spec = plan(ROOT/'source.zip',read_json(ROOT/'grant.json'))
    require(read_json(ROOT/'jobs.json')==spec,'changed inputs')
    return spec


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='prepare':
        a.prepare_jobs(ROOT,plan(ROOT/'source.zip',read_json(ROOT/'grant.json')))
    elif stage=='render':
        from kao2koe.audition_mlx import render_jobs
        render_jobs(ROOT,checked()['jobs'])
    elif stage=='decode':
        a.decode_jobs(ROOT,checked()['jobs'])
    elif stage in ('medium','small'):
        a.transcribe_jobs(ROOT,checked()['jobs'],stage,Path(sys.argv[2]))
    elif stage=='select':
        spec = checked()
        a.select_jobs(ROOT,spec['jobs'])
        a.audit_jobs(ROOT,spec['jobs'],len(spec['images']))
    elif stage=='ecapa':
        a.speakers_jobs(ROOT,checked()['jobs'],Path(sys.argv[2]))
    else:
        raise ValueError(stage)
