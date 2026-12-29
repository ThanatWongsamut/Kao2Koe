"""M2.7 paired evaluation of explicit adult voice directions against M2.6."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from . import auditions as a
from . import compatibility as c
from .pilot import digest
from .preprocess import require
from .similarity import read_json

MODES = (*c.MODELS, 'pitch')
CONDITIONS = ('baseline', 'fixed_seed', 'selected')
STATES = ('aligned', 'mismatch', 'uncertain')
SCOPE = 'private_local_paired_auditions'


def slot(row):
    return row['character'], row['rank']


def validate_run(root):
    """The comparison fixes the original briefs. Creative overrides are separate runs."""
    run, prev, old = (root / name for name in ('m2.7', 'm2.6', 'm2.5'))
    grant = read_json(run / 'audition-review.json')
    require(grant['scope'] == SCOPE and grant['reviewer'] and grant['evidence']
            and grant['parent'] == read_json(prev / 'verification.json')['id']
            and grant['baseline'] == {f: digest(prev / f) for f in
                                      ('verification.json', 'private.json', 'summary.json')},
            'incomplete or stale paired review')
    require(digest(prev / 'summary.json') ==
            digest(Path('experiments/m2_6_compatibility/summary.json')), 'wrong M2.6 summary')
    require(read_json(old / 'summary.json') ==
            read_json(Path('experiments/m2_5_auditions/summary.json')), 'wrong M2.5 summary')
    require(digest(run / 'descriptions.json') == digest(old / 'descriptions.json'),
            'visual directions changed')
    baseline, _ = c.inputs(root, prev)
    targets = {r['character']: r['target'] for r in baseline}
    require(targets == grant['presentation'], 'paired study requires original targets')
    jobs = a.checked(run)
    original = read_json(old / 'jobs.json')['jobs']
    for b, n in zip(original, jobs, strict=True):
        expected = a.with_presentation(b['prompt'], targets[b['character']])
        require(n == dict(b, prompt=expected), 'unpaired prompt, script or seed')
    return baseline, jobs


def inputs(root):
    run = root / 'm2.7'
    baseline, jobs = validate_run(root)
    selections = read_json(run / 'candidates.json')
    selected = {slot(r): r for r in selections['candidates']}
    require(len(selected) == len(selections['candidates']) == 72 and
            set(selected) == set(map(slot, baseline)), 'incomplete selection')
    by_id = {j['clip']: j for j in jobs}
    small, medium = (read_json(run / (size + '.json')) for size in ('small', 'medium'))
    arms = {'baseline': baseline, 'fixed_seed': [], 'selected': []}
    audio = {}
    for b in baseline:
        chosen = selected[slot(b)]
        for arm, clip in [('fixed_seed', b['clip']), ('selected', chosen['clip'])]:
            job = by_id[clip]
            require(slot(job) == slot(b) and job['direction'] == b['direction']
                    and job['language'] == b['language'] and job['domain'] == b['domain'],
                    'direction mismatch')
            path, meta = a.verified_wav(run, clip)
            require(meta['sha256'] == small[clip]['sha256'] == medium[clip]['sha256'],
                    'transcript mismatch')
            if arm == 'selected':
                require(meta['sha256'] == chosen['sha256'] and all(chosen[k] == job[k] for k in job),
                        'candidate metadata mismatch')
            x, rate = sf.read(path)
            require(rate == 48000 and x.ndim == 1 and np.isfinite(x).all()
                    and np.isclose(len(x) / rate, meta['seconds']), 'invalid master')
            audio[clip] = x
            check = any(a.edits(job, table[clip]['transcript']) for table in (medium, small))
            arms[arm].append(dict(b, clip=clip, seconds=meta['seconds'], asr_review=check))
    return arms, audio


def score(rows, parts):
    c.pace(rows)
    for cid in sorted({r['character'] for r in rows}):
        trio = [r for r in rows if r['character'] == cid]
        require(sorted(r['rank'] for r in trio) == [1, 2, 3], 'incomplete trio')
        c.score_trio(trio, parts)


def outcome(rows):
    summary = dict(overall=c.tally(rows), pace=Counter(r['pace_check'] for r in rows),
                   full_pool=Counter(c.outcome(r['full_pool'], r['target']) for r in rows),
                   rank1_and_register=sum(r['rank'] == 1 and r['presentation'] == 'aligned'
                                          and r['register_check'] == 'aligned' for r in rows))
    for field in ('language', 'domain', 'target'):
        summary[field] = {k: c.tally([r for r in rows if r[field] == k])
                          for k in sorted({r[field] for r in rows})}
    summary['register'] = {}
    for reg in c.REGISTERS:
        subset = [r for r in rows if r['register'] == reg]
        estimates = [r['hz'] for r in subset if r['hz'] is not None]
        summary['register'][reg] = dict(counts=Counter(r['presentation'] for r in subset),
                                        reliable=len(estimates),
                                        median_hz=round(float(np.median(estimates)), 1) if estimates else None)
    return summary


def paired(before, after):
    """Keep all three correlated directions together when estimating uncertainty."""
    require(len(before) == len(after) == 72 and len(set(map(slot, before))) == 72,
            'expected 72 paired directions')
    fields = ('character', 'rank', 'direction', 'language', 'domain', 'target', 'letter')
    transitions = {k: Counter() for k in STATES}
    for b, n in zip(before, after, strict=True):
        require(all(b[k] == n[k] for k in fields), 'paired slots changed')
        transitions[b['presentation']][n['presentation']] += 1
    blocks = []
    for cid in sorted({r['character'] for r in before}):
        pair = [c.tally([r for r in rows if r['character'] == cid]) for rows in (before, after)]
        require(all(v['clips'] == 3 for v in pair), 'expected 3 clips per character')
        blocks.append(pair)
    rng = np.random.default_rng(2700)
    draws = rng.integers(0, len(blocks), size=(20000, len(blocks)))
    metrics = {}
    for field in ('aligned', 'mismatch', 'has_alignment', 'rank1_aligned', 'has_both'):
        delta = np.array([n[field] - b[field] for b, n in blocks])
        scale = 100 / (3 if field in ('aligned', 'mismatch') else 1)
        interval = np.quantile(delta[draws].mean(axis=1) * scale, [.025, .975])
        metrics[field] = dict(gained=int((delta > 0).sum()), lost=int((delta < 0).sum()),
                              unchanged=int((delta == 0).sum()), delta_pp=round(float(delta.mean() * scale), 2),
                              interval_pp=interval.round(2).tolist())
    return dict(transitions={k: {v: transitions[k][v] for v in STATES} for k in STATES},
                characters=metrics, same_seed=sum(b['clip'] == n['clip'] for b, n in zip(before, after)))


def report(root, arms, parts):
    prev, run = root / 'm2.6', root / 'm2.7'
    frozen = {m: read_json(prev / f'{m}.json') for m in MODES}
    require(all(v['verification'] == digest(prev / 'verification.json') for v in frozen.values()),
            'M2.6 cache changed')
    score(arms['baseline'], {m: v['data'] for m, v in frozen.items()})
    require(arms['baseline'] == read_json(prev / 'private.json'), 'M2.6 replay mismatch')
    published = read_json(prev / 'summary.json')
    require(all(published[k] == v for k, v in outcome(arms['baseline']).items()
                if k != 'register'),
            'M2.6 aggregate mismatch')
    for arm in CONDITIONS[1:]:
        score(arms[arm], parts)
    results = {k: outcome(arms[k]) for k in CONDITIONS}
    results['paired'] = {k: paired(arms['baseline'], arms[k]) for k in CONDITIONS[1:]}
    medians = {}
    for name, folder in [('baseline', root / 'm2.5'), ('selected', run)]:
        choices = read_json(folder / 'candidates.json')
        # The original M2.5 candidate file predates the aggregate wording count.
        for lang, metrics in choices['summary']['languages'].items():
            count = sum(r['asr_review'] for r in arms[name] if r['language'] == lang)
            require(metrics.setdefault('review_wording', count) == count, 'wording count changed')
        require(choices['summary'] == read_json(folder / 'summary.json'),
                'inconsistent selection summary')
        require(set(r['clip'] for r in arms[name]) == {r['clip'] for r in choices['candidates']},
                'wrong set of clips')
        medians[name] = {p['character']: float(np.median(p['cosines'])) for p in choices['panels']}
    require(len(medians['baseline']) == 24 and medians['baseline'].keys() == medians['selected'].keys(),
            'unpaired diversity scores')
    results['higher_panel_median_cosine'] = sum(
        medians['selected'][cid] > value for cid, value in medians['baseline'].items())
    results['auditions'] = {k: read_json(root / name / 'summary.json')
                            for k, name in [('baseline', 'm2.5'), ('selected', 'm2.7')]}
    results['controls'] = {lang: c.check_controls(parts, lang) for lang in c.LANGUAGES}
    require(results['controls'] == published['controls'], 'comparison pool changed')
    c.write(run / 'paired-private.json', arms)
    c.write(run / 'comparison.json', results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=(*MODES, 'report', 'validate'))
    parser.add_argument('--root', type=Path, default=Path('runs'))
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    run = args.root / 'm2.7'
    if args.mode == 'validate':
        validate_run(args.root)
        return
    arms, audio = inputs(args.root)
    stamp = {f: digest(run / f) for f in ('jobs.json', 'candidates.json', 'medium.json', 'small.json')}
    if args.mode in MODES:
        data = c.extract(args.root, audio, args.mode, args.checkpoint)
        c.write(run / f'comparison-{args.mode}.json', dict(files=stamp, data=data))
    else:
        cache = {m: read_json(run / f'comparison-{m}.json') for m in MODES}
        require(all(v['files'] == stamp for v in cache.values()), 'stale comparison cache')
        report(args.root, arms, {m: v['data'] for m, v in cache.items()})


if __name__ == '__main__':
    main()
