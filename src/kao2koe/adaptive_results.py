"""M2.9 offline paired comparison. The baseline is the exact M2.8 review set."""
import argparse
from collections import Counter
from itertools import combinations, product
from pathlib import Path

import numpy as np

from . import adaptive, age_screen, auditions as a, compatibility as c, feedback as f, presentation as p
from .pilot import digest
from .preprocess import require
from .similarity import read_json

ARMS = ('baseline', 'fixed_seed', 'standard', 'selected')


def validate(root):
    run, old = root / 'm2.9', root / 'm2.8'
    grant = read_json(run / 'audition-review.json')
    require(grant['scope'] == adaptive.SCOPE and grant['baseline'] ==
            {key: digest(old / key) for key in ('comparison.json', 'paired-private.json',
                                               'jobs.json', 'candidates.json')}
            and digest(old / 'comparison.json') == digest(Path('experiments/m2_8_casting/comparison.json'))
            and digest(run / 'descriptions.json') == digest(old / 'descriptions.json'), 'wrong baseline')
    rows = read_json(old / 'paired-private.json')['selected']
    require(f.summarize(rows) == read_json(old / 'comparison.json')['selected'], 'replay mismatch')
    jobs = a.checked(run)
    for before, after in zip(read_json(old / 'jobs.json')['jobs'], jobs, strict=True):
        require(dict(before, prompt=after['prompt']) == after and before['prompt'] != after['prompt'],
                'unpaired generation plan')
    for row in rows:
        item = grant['adaptive'][row['character']][row['direction']]
        require(item['age'] == row['brief_age'] and item['letter'] == row['letter']
                and grant['presentation'][row['character']] == row['target'], 'brief changed')
    return rows, jobs, grant['adaptive']


def extract(root, mode, checkpoint, wait):
    f.extract(root, mode, checkpoint, wait, validator=validate, current='m2.9', previous='m2.8')


def pitch_result(hz, item):
    if hz is None:
        return 'uncertain'
    if hz < item['low']:
        return 'below'
    if hz > item['high']:
        return 'above'
    return 'inside'


def choose(grid, scores, *, use_spectrum=True):
    """Pick three different casting slots without requiring a pitch order."""
    groups = [[r for r in grid if r['rank'] == i] for i in (1, 2, 3)]
    require(len(grid) == 9 and len({r['character'] for r in grid}) == 1 and
            all(sorted(v['take'] for v in g) == [1, 2, 3] for g in groups), 'incomplete panel')

    def quality(trio):
        sims = [scores['new-' + x['clip']]['new-' + y['clip']] for x, y in combinations(trio, 2)]
        return (sum(r['technical_flag'] for r in trio), sum(r['medium_edits'] for r in trio),
                sum(s >= a.PAIR_LIMIT for s in sims), max(sims))

    def priority(trio):
        return (sum(r['language'] == 'en' and r['low_hf'] for r in trio) if use_spectrum else 0,
                -sum(r['pitch_fit'] == 'inside' for r in trio), -sum(r['pace_ok'] for r in trio),
                quality(trio)[-1], tuple(r['take'] for r in trio))

    trios = list(product(*groups))
    best = min(map(quality, trios))
    eligible = [t for t in trios if quality(t)[:3] == best[:3]
                and quality(t)[3] <= best[3] + f.MAX_DRIFT]
    return min(eligible, key=priority)


def add_checks(row, item, waveform):
    row.update(adaptive_pitch=item['pitch'], target_low=item['low'], target_high=item['high'],
               target_center=item['center'], pitch_fit=pitch_result(row['hz'], item),
               last_choice=item['picks'], issue=item['reason'], age_choice=item['age_choice'])
    row.update({field: waveform[field] for field in ('low_hf', 'hf_db', 'presence_db', 'clipped',
                                                       'peak_dbfs', 'rms_dbfs', 'tail_db', 'silence_ms',
                                                       'max_step_db')})
    return row


def assemble(root, rows, jobs, settings, parts):
    from .audio_audit import waveform
    import soundfile as sf

    run = root / 'm2.9'
    trials = read_json(run / 'selection.json')
    require(trials['plan_sha256'] == digest(run / 'jobs.json'), 'stale standard selection')
    standard = {p.slot(r): r for r in read_json(run / 'candidates.json')['candidates']}
    small = read_json(run / 'small.json')
    original = {p.slot(r): r for r in rows}
    require(set(standard) == set(original) and len(original) == 72, 'missing slots')
    grids, records = {}, {}
    for job, rec in zip(jobs, trials['trials'], strict=True):
        key = job['clip']
        path, stats = a.verified_wav(run, key)
        pitch = parts['pitch'][key]
        require(all(rec[k] == v for k, v in job.items()) and
                stats['sha256'] == rec['sha256'] == small[key]['sha256'] == pitch['sha256'],
                'wrong source or scores')
        b = original[p.slot(job)]
        new = dict(b, **{k: rec[k] for k in ('clip', 'seconds', 'seed', 'sha256', 'take', 'medium_edits',
                                             'technical_flag')})
        new.update(hz=pitch['hz'], small_edits=a.edits(job, small[key]['transcript']),
                   pace_ok=f.pace_match(rec['seconds'], b['tempo'], b['line_median_seconds']))
        new['asr_review'] = bool(new['medium_edits'] or new['small_edits'])
        item = settings[b['character']][b['direction']]
        records[key] = add_checks(new, item, waveform(sf.read(path)[0]))
        grids.setdefault(b['character'], []).append(new)
    arms = {key: [] for key in (*ARMS, 'no_spectrum')}
    for name in ('selected', 'no_spectrum'):
        choice = {p.slot(r): r for grid in grids.values()
                  for r in choose(grid, parts['ecapa']['pairs'], use_spectrum=name == 'selected')}
        arms[name] = [choice[p.slot(b)].copy() for b in rows]
    for b in rows:
        path, stats = a.verified_wav(root / 'm2.8', b['clip'])
        require(stats['sha256'] == b['sha256'], 'M2.8 master changed')
        item = settings[b['character']][b['direction']]
        arms['baseline'].append(add_checks(b.copy(), item, waveform(sf.read(path)[0])))
        fixed = records[b['clip']]
        require(fixed['seed'] == b['seed'], 'seed mismatch')
        arms['fixed_seed'].append(fixed.copy())
        arms['standard'].append(records[standard[p.slot(b)]['clip']].copy())
    return arms


def metrics(rows):
    base = f.group_metrics([dict(r, register_check='unused') for r in rows])
    # Old register ordering is not an M2.9 target.
    for key in ('ordered_trios', 'register_aligned', 'register_uncertain', 'has_both'):
        base.pop(key)
    base.update(inside=sum(r['pitch_fit'] == 'inside' for r in rows),
                above=sum(r['pitch_fit'] == 'above' for r in rows),
                below=sum(r['pitch_fit'] == 'below' for r in rows),
                pitch_uncertain=sum(r['pitch_fit'] == 'uncertain' for r in rows),
                all_inside=sum(all(v['pitch_fit'] == 'inside' for v in rows if v['character'] == cid)
                               for cid in {r['character'] for r in rows}),
                english_low_hf=sum(r['language'] == 'en' and r['low_hf'] for r in rows))
    return base


def describe(rows):
    result = dict(overall=metrics(rows))
    for field in ('language', 'age_group', 'domain'):
        result[field] = {value: metrics([r for r in rows if r[field] == value])
                         for value in sorted({r[field] for r in rows})}
    return result


def effects(before, after):
    result = f.bootstrap(before, after)
    ids = sorted({r['character'] for r in before})
    counts = np.array([sum(int(b['pitch_fit'] == 'inside') - int(a0['pitch_fit'] == 'inside')
                           for a0, b in zip(before, after, strict=True) if a0['character'] == cid)
                       for cid in ids])
    rng = np.random.default_rng(2900)
    boot = rng.choice(counts, (20000, len(ids))).mean(axis=1)/3
    result['inside'] = dict(delta=round(float(counts.mean()/3), 5),
                            interval=np.quantile(boot, [.025, .975]).round(5).tolist(),
                            lower=int((counts < 0).sum()), higher=int((counts > 0).sum()))
    return result


def report(root):
    from .audio_audit import metrics as audio_metrics
    run = root / 'm2.9'
    rows, jobs, settings = validate(root)
    parts = {}
    for m in f.MODES:
        cache = read_json(run / f'eval-{m}.json')
        require(cache['plan'] == digest(run / 'jobs.json'), 'stale measurements')
        parts[m] = cache['data']
    age = read_json(run / 'age.json')
    require(age['revision'] == age_screen.REVISION and age['model'] == age_screen.MODEL,
            'wrong age checkpoint')
    arms = assemble(root, rows, jobs, settings, parts)
    result = {}
    for name, records in arms.items():
        f.enrich(records, parts, 'old-' if name == 'baseline' else 'new-', age['estimates'])
        for b, r in zip(rows, records, strict=True):
            require(p.slot(r) == p.slot(b) and r['letter'] == b['letter'], 'unpaired slot')
            require(pitch_result(r['hz'], {'low': r['target_low'], 'high': r['target_high']})
                    == r['pitch_fit'], 'pitch changed')
        if name in ARMS:
            result[name] = describe(records)
    require(f.summarize(arms['baseline']) == f.summarize(rows), 'M2.8 metrics changed')
    require(all(abs(b['age_estimate'] - r['age_estimate']) < .01
                for b, r in zip(rows, arms['baseline'], strict=True)), 'age replay changed')
    for cid in {r['character'] for r in rows}:
        for key in ('technical_flag', 'medium_edits'):
            costs = [sum(v[key] for v in arms[arm] if v['character'] == cid)
                     for arm in ('standard', 'selected', 'no_spectrum')]
            require(len(set(costs)) == 1, 'quality guardrail failed')
    result['paired'] = {arm: effects(arms['baseline'], arms[arm]) for arm in ARMS[1:]}
    result['same_seed'] = {arm: sum(x['seed'] == y['seed'] for x, y in zip(arms['baseline'], arms[arm]))
                           for arm in ARMS[1:]}
    result['generation'] = dict(takes=len(jobs), technical_flags=sum(
        r['technical_flag'] for r in read_json(run / 'selection.json')['trials']))
    result['review'] = dict(issues=Counter(r['issue'] or 'unspecified' for r in arms['baseline']),
                            age=Counter(r['age_choice'] or 'unspecified' for r in arms['baseline']),
                            picks=Counter(r['last_choice'] for r in arms['baseline']),
                            pitch_directions=Counter(r['adaptive_pitch'] for r in arms['baseline']))
    result['spectrum_changes'] = sum(x['clip'] != y['clip'] for x, y in
                                     zip(arms['no_spectrum'], arms['selected'], strict=True))
    result['selection_changes'] = sum(x['clip'] != y['clip'] for x, y in
                                      zip(arms['standard'], arms['selected'], strict=True))
    result['english_review'] = read_json(run / 'english.json')
    result['english'] = {}
    result['within_character_hf'] = {}
    for name, records in arms.items():
        english = [r for r in records if r['language'] == 'en']
        # Compare tagged and untagged slots within the same English character.
        gaps = []
        for cid in sorted({r['character'] for r in english}):
            tagged, rest = [[r['hf_db'] for r in english if r['character'] == cid
                             and (r['issue'] == 'Audio quality') == flag] for flag in (True, False)]
            if tagged and rest:
                gaps.append(float(np.mean(tagged) - np.mean(rest)))
        if gaps:
            result['within_character_hf'][name] = dict(characters=len(gaps),
                tagged_lower=sum(v < 0 for v in gaps), mean_gap_db=round(float(np.mean(gaps)), 3))
        result['english'][name] = {label: audio_metrics([r for r in english
                                                       if (r['issue'] == 'Audio quality') == tagged])
                                   for label, tagged in [('tagged', True), ('other', False)]}
    for label, summary in result['english']['baseline'].items():
        audit = result['english_review']['M2.8'][label]
        require(all(value == audit[k] for k, value in summary.items() if k != 'medians')
                and all(value == audit['medians'][k] for k, value in summary['medians'].items()
                        if k != 'seconds'), 'English baseline changed')
    result['review_slices'] = {}
    for label in ('Age', 'Pitch', 'neither', 'high'):
        section = {}
        for name in ('baseline', 'selected'):
            field = {'neither': 'last_choice', 'high': 'register'}.get(label, 'issue')
            group = [r for r in arms[name] if r[field] == label]
            section[name] = dict(n=len(group), inside=sum(r['pitch_fit'] == 'inside' for r in group),
                                 **{k: v for k, v in f.age_metrics(group).items() if k != 'n'})
        result['review_slices'][label] = section
    # Historical register order and the earlier recommendation have no meaning for adaptive slots.
    for records in arms.values():
        for r in records:
            for k in ('listen_first', 'register_check', 'prior_choice'):
                r.pop(k, None)
    c.write(run / 'paired-private.json', arms)
    c.write(run / 'comparison.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=(*f.MODES, 'report', 'validate'))
    parser.add_argument('--root', type=Path, default=Path('runs'))
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    if args.mode == 'report':
        report(args.root)
    elif args.mode == 'validate':
        validate(args.root)
    else:
        extract(args.root, args.mode, args.checkpoint, args.wait)


if __name__ == '__main__':
    main()
