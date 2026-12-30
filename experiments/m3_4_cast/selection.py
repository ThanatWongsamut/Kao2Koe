"""Review-assisted selection. Reads cue labels only, never embeddings."""
from collections import Counter
from . import design as d


def validate(rows):
    jobs = d.jobs()
    if [r['file'] for r in rows] != [job['file'] for job in jobs]:
        raise ValueError('expected each planned image once in plan order')
    for row in rows:
        s = row['ratings']
        if not isinstance(s, str) or len(s) != 4 or set(s) - set('YPN'):
            raise ValueError('four cue grades required')
        for flag in ['corner_mark', 'quality_failure']:
            if type(row[flag]) is not bool:
                raise ValueError('expected a boolean flag')


def passes(r):
    return r['ratings'] == 'YYYY' and not r['corner_mark'] and not r['quality_failure']


def rank(r):
    return (passes(r), not r['quality_failure'], not r['corner_mark'], r['ratings'].count('Y'),
            r['ratings'].count('P'), int(r['file'][-8:-4]))


def select(rows):
    validate(rows)
    return [max(rows[i:i+3], key=rank) for i in range(0, len(rows), 3)]


def counts(rows):
    cues = Counter(''.join(r['ratings'] for r in rows))
    return dict(images=len(rows), clear=cues['Y'], partial=cues['P'], missing=cues['N'],
                four_clear=sum(r['ratings']=='YYYY' for r in rows),
                corner_marks=sum(r['corner_mark'] for r in rows),
                quality_failures=sum(r['quality_failure'] for r in rows),
                passed=sum(map(passes, rows)))


def pairs(chosen):
    if len(chosen) % 2:
        raise ValueError('incomplete pairs')
    return dict(**counts(chosen), pairs=len(chosen)//2,
                passing_pairs=sum(passes(a) and passes(b) for a,b in zip(chosen[::2], chosen[1::2])))


def report(rows):
    chosen = select(rows)
    return dict(all_candidates=counts(rows), by_style={s: counts([r for r in rows if '-'+s+'-' in r['file']])
                                                     for s in d.STYLES},
                first_four=counts(rows[:24]), first_four_selected=pairs(chosen[:8]),
                selected=pairs(chosen), new_twenty_selected=pairs(chosen[8:]),
                fixed_seed={str(seed): pairs(rows[j::3]) for j,seed in enumerate(d.SEEDS)},
                chosen_seeds=dict(Counter(r['file'][-8:-4] for r in chosen)))
