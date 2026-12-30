"""Review-assisted selection. Reads cue labels only, never embeddings."""
from collections import Counter
import json
from . import design as d


def load_review(root):
    review = json.loads((root/'review.json').read_text(encoding='utf8'))
    if review.get('plan') != d.fingerprint(d.plan()):
        raise ValueError('incorrect review plan')
    reviewer = review.get('reviewer')
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError('identify the review method')
    validate(review['records'])
    return review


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


def coverage(rows):
    """Count briefs with at least one qualifying candidate in each style."""
    def both(test):
        return sum(any(map(test, rows[i:i+3])) and any(map(test, rows[i+3:i+6]))
                   for i in range(0, len(rows), 6))

    return dict(four_clear=both(lambda r: r['ratings'] == 'YYYY'),
                unmarked=both(lambda r: not r['corner_mark']),
                clear_and_quality_ok=both(lambda r: r['ratings'] == 'YYYY' and not r['quality_failure']),
                passed=both(passes))


def report(rows):
    chosen = select(rows)
    return dict(all_candidates=counts(rows), by_style={s: counts([r for r in rows if '-'+s+'-' in r['file']])
                                                     for s in d.STYLES},
                pair_coverage=coverage(rows),
                first_four=counts(rows[:24]), first_four_selected=pairs(chosen[:8]),
                selected=pairs(chosen), new_twenty_selected=pairs(chosen[8:]),
                fixed_seed={str(seed): pairs(rows[j::3]) for j,seed in enumerate(d.SEEDS)},
                corner_marks_by_seed={style: {str(seed): sum(r['corner_mark'] for r in rows[i*3+j::6])
                                              for j, seed in enumerate(d.SEEDS)}
                                      for i, style in enumerate(d.STYLES)},
                chosen_seeds=dict(Counter(r['file'][-8:-4] for r in chosen)))
