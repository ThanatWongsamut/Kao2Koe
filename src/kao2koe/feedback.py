"""M2.8 paired, feedback-informed casting pilot. Keep individual rows private."""
import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import soundfile as sf

from . import age_screen, auditions as a, casting, compatibility as c, presentation as p
from .benchmark import similarities
from .encoders import frozen_inputs, load_ecapa
from .pilot import digest
from .preprocess import require
from .similarity import load_encoder, read_json

ARMS = ('baseline', 'fixed_seed', 'standard', 'selected')
REGS = ('low', 'middle', 'high')
MODES = ('pitch', 'ecapa', 'wavlm')
MAX_DRIFT = .08


def validate(root):
    prior, run = root / 'm2.7', root / 'm2.8'
    grant = read_json(run / 'audition-review.json')
    require(grant['scope'] == 'private_local_feedback_auditions'
            and grant['baseline'] == {f: digest(prior / f) for f in
                                      ('comparison.json', 'paired-private.json', 'jobs.json', 'candidates.json')}
            and digest(prior / 'comparison.json') == digest(Path('experiments/m2_7_presentation/comparison.json'))
            and digest(prior / 'descriptions.json') == digest(run / 'descriptions.json'),
            'wrong M2.7 inputs')
    rows = read_json(prior / 'paired-private.json')['selected']
    jobs = a.checked(run)
    for old, job in zip(read_json(prior / 'jobs.json')['jobs'], jobs, strict=True):
        require(dict(old, prompt=job['prompt']) == job and old['prompt'] != job['prompt'],
                'changed slot, seed or spoken line')
    require(p.outcome(rows) == read_json(prior / 'comparison.json')['selected'], 'M2.7 replay mismatch')
    for row in rows:
        cid = row['character']
        detail = grant['casting'][cid][row['direction']]
        require(detail['letter'] == row['letter'] and detail['age'] == row['brief_age']
                and grant['presentation'][cid] == row['target'], 'character or review changed')
    return rows, jobs, grant['casting']


def extract(root, mode, checkpoint, wait, *, validator=validate, current='m2.8', previous='m2.7'):
    rows, jobs, _ = validator(root)
    run = root / current
    if mode == 'pitch':
        data = {}
        for job in sorted(jobs, key=lambda r: (r['language'], r['take'], r['clip'])):
            key = job['clip']
            wav, meta = a.verified_wav(run, key, wait)
            y, sr = sf.read(wav)
            require(sr == 48000 and y.ndim == 1, 'invalid master')
            data[key] = dict(c.pitches({key: y})[key], sha256=meta['sha256'])
            if len(data) % 24 == 0:
                print('pitch', len(data), flush=True)
    else:
        grid = frozen_inputs(root / 'grid')
        audio = {k: x for k, x in grid.items() if '_' in k}
        hashes = {}
        for folder, records, prefix in ((root / previous, rows, 'old-'), (run, jobs, 'new-')):
            for job in records:
                key = prefix + job['clip']
                path, meta = a.verified_wav(folder, job['clip'], wait)
                y, sr = sf.read(path)
                require(sr == 48000 and y.ndim == 1 and np.isfinite(y).all(), 'invalid audio')
                hashes[key] = meta['sha256']
                audio[key] = y
        encoder = load_ecapa(checkpoint, True) if mode == 'ecapa' else load_encoder(checkpoint, True)
        matrix = similarities(audio, encoder)
        controls = [k for k in audio if k not in hashes]
        data = dict(hashes=hashes, scores={k: {v: r[v] for v in controls} for k, r in matrix.items()},
                    pairs={})
        for prefix, records in (('old-', rows), ('new-', jobs)):
            for row in records:
                key = prefix + row['clip']
                data['pairs'][key] = {prefix + v['clip']: matrix[key][prefix + v['clip']]
                                      for v in records if v['character'] == row['character']}
    c.write(run / f'eval-{mode}.json', dict(plan=digest(run / 'jobs.json'), data=data))


def pace_match(seconds, target, reference):
    if target == 'steady':
        return abs(seconds / reference - 1) <= .10
    return seconds > 1.05 * reference if target == 'slow' else seconds < .95 * reference


def choose(trials, similarities_by_clip):
    """Maximize register separation and delivery contrast within the quality guardrails."""
    groups = [[r for r in trials if r['register'] == reg] for reg in REGS]
    require(len(trials) == 9 and all(sorted(r['take'] for r in g) == [1, 2, 3] for g in groups)
            and len({r['character'] for r in trials}) == 1, 'invalid take grid')

    def quality(trio):
        sims = [similarities_by_clip[x['clip']][y['clip']] for x, y in combinations(trio, 2)]
        return (sum(r['technical_flag'] for r in trio), sum(r['medium_edits'] for r in trio),
                sum(s >= a.PAIR_LIMIT for s in sims), max(sims))

    def contrast(trio):
        lo, mid, hi = [r['hz'] for r in trio]
        gaps = [12 * np.log2(y / x) if x and y else 0 for x, y in ((lo, mid), (mid, hi))]
        return (-sum(x >= 1 for x in gaps), -sum(r['pace_ok'] for r in trio),
                quality(trio)[3], tuple(r['take'] for r in trio))

    pool = list(product(*groups))
    floor = min(map(quality, pool))
    eligible = [t for t in pool if quality(t)[:3] == floor[:3] and quality(t)[3] <= floor[3] + MAX_DRIFT]
    return min(eligible, key=contrast)


def arms_for(root, rows, jobs, feedback, parts):
    run, old = root / 'm2.8', root / 'm2.7'
    selections = read_json(run / 'selection.json')
    require(selections['plan_sha256'] == digest(run / 'jobs.json'), 'wrong job table')
    standard = {p.slot(r): r for r in read_json(run / 'candidates.json')['candidates']}
    previous = {r['clip']: r for r in read_json(old / 'candidates.json')['candidates']}
    small = read_json(run / 'small.json')
    by_slot = {p.slot(r): r for r in rows}
    require(len(standard) == len(by_slot) == len(previous) == 72, 'incomplete audition sets')
    trials, per_character = {}, {}
    for job, rec in zip(jobs, selections['trials'], strict=True):
        key = rec['clip']
        _, stats = a.verified_wav(run, key)
        require(all(rec[k] == v for k, v in job.items()) and
                stats['sha256'] == rec['sha256'] == small[key]['sha256'] == parts['pitch'][key]['sha256'],
                'wrong master or score')
        b = by_slot[p.slot(rec)]
        item = feedback[rec['character']][rec['direction']]
        role, _, tempo = casting.style(rec['direction'], b['register'], item['choice'])
        record = dict(b, clip=key, seed=rec['seed'], sha256=rec['sha256'], seconds=stats['seconds'],
                      role=role, tempo=tempo, take=rec['take'], prior_choice=item['choice'],
                      technical_flag=rec['technical_flag'], medium_edits=rec['medium_edits'],
                      small_edits=a.edits(job, small[key]['transcript']), hz=parts['pitch'][key]['hz'])
        record['asr_review'] = bool(record['medium_edits'] or record['small_edits'])
        record['pace_ok'] = pace_match(record['seconds'], tempo, b['line_median_seconds'])
        trials[key] = record
        per_character.setdefault(b['character'], []).append(record)

    ecapa = parts['ecapa']['pairs']
    sims = {k: {v['clip']: ecapa['new-' + k]['new-' + v['clip']]
                for v in per_character[r['character']]} for k, r in trials.items()}
    selected = {p.slot(r): r for grid in per_character.values() for r in choose(grid, sims)}
    arms = {name: [] for name in ARMS}
    for b in rows:
        key = b['clip']
        source = previous[key]
        fixed = trials[key]
        require(fixed['seed'] == source['seed'] and p.slot(b) == p.slot(fixed), 'seed changed')
        baseline = dict(b, seed=source['seed'], sha256=source['sha256'], take=source['take'],
                        technical_flag=source['technical_flag'], medium_edits=source['medium_edits'],
                        small_edits=source['small_edits'], prior_choice=fixed['prior_choice'],
                        role=fixed['role'], tempo=fixed['tempo'],
                        pace_ok=pace_match(b['seconds'], fixed['tempo'], b['line_median_seconds']))
        arms['baseline'].append(baseline)
        arms['fixed_seed'].append(fixed.copy())
        arms['standard'].append(trials[standard[p.slot(b)]['clip']].copy())
        arms['selected'].append(selected[p.slot(b)].copy())
    return arms


def age_metrics(rows):
    return dict(n=len(rows), band_matches=sum(r['band_match'] for r in rows),
                mean_error=round(float(np.mean([r['error_years'] for r in rows])), 2),
                mean_estimate=round(float(np.mean([r['age_estimate'] for r in rows])), 2))


def enrich(rows, parts, prefix, ages):
    for r in rows:
        key = prefix + r['clip']
        require(all(parts[m]['hashes'][key] == r['sha256'] for m in c.MODELS), 'changed audio hashes')
        estimate = ages[r['sha256']]
        r.update(age_estimate=estimate, error_years=round(abs(r['brief_age'] - estimate), 3),
                 band_match=age_screen.band(estimate) == age_screen.band(r['brief_age']))
    pitch = {r['clip']: {k: r[k] for k in ('hz', 'short_hz', 'long_hz')} for r in rows}
    if prefix == 'new-':
        pitch = {k: {f: v[f] for f in ('hz', 'short_hz', 'long_hz')} for k, v in parts['pitch'].items()}
    scores = {m: {r['clip']: parts[m]['scores'][prefix + r['clip']] for r in rows} for m in c.MODELS}
    for cid in sorted({r['character'] for r in rows}):
        trio = [r for r in rows if r['character'] == cid]
        # The original M2.7 pace fields are replaced below before assigning playback priority.
        for r in trio:
            r['pace_target'] = r['tempo']
            r['pace_check'] = 'aligned' if r['pace_ok'] else 'off'
        c.score_trio(trio, dict(scores, pitch=pitch))
        for m in c.MODELS:
            pairs = parts[m]['pairs']
            sims = [pairs[prefix + x['clip']][prefix + y['clip']] for x, y in combinations(trio, 2)]
            for r in trio:
                r[m + '_panel_mean'] = round(float(np.mean(sims)), 6)
                r[m + '_panel_median'] = round(float(np.median(sims)), 6)


def group_metrics(rows):
    measurements = dict(**age_metrics(rows), **c.tally(rows), delivery=sum(r['pace_ok'] for r in rows),
                        medium=sum(r['medium_edits'] == 0 for r in rows),
                        small=sum(r['small_edits'] == 0 for r in rows),
                        technical_flags=sum(r['technical_flag'] for r in rows))
    characters = {r['character'] for r in rows}
    measurements['has_age_band'] = sum(
        any(r['band_match'] for r in rows if r['character'] == cid) for cid in characters)
    measurements['has_age_and_presentation'] = sum(
        any(r['band_match'] and r['presentation'] == 'aligned' for r in rows if r['character'] == cid)
        for cid in characters)
    for m in c.MODELS:
        measurements[m + '_mean'] = round(float(np.mean([r[m + '_panel_mean'] for r in rows])), 5)
    return measurements


def bootstrap(before, after):
    fields = ('error_years', 'band_match', 'pace_ok', 'ecapa_panel_mean', 'wavlm_panel_mean')
    rng = np.random.default_rng(2800)
    ids = sorted({r['character'] for r in before})
    draws = rng.integers(0, len(ids), size=(20000, len(ids)))
    result = {}
    for field in fields:
        deltas = np.array([np.mean([float(y[field]) - float(x[field])
                                   for x, y in zip(before, after, strict=True) if x['character'] == cid])
                           for cid in ids])
        interval = np.quantile(deltas[draws].mean(axis=1), [.025, .975])
        result[field] = dict(delta=round(float(deltas.mean()), 5), interval=interval.round(5).tolist(),
                             lower=int((deltas < -1e-6).sum()), higher=int((deltas > 1e-6).sum()))
    return result


def summarize(rows):
    results = {'overall': group_metrics(rows)}
    for field in ('language', 'domain', 'age_group'):
        results[field] = {key: group_metrics([r for r in rows if r[field] == key])
                          for key in sorted({r[field] for r in rows})}
    return results


def report(root):
    run = root / 'm2.8'
    rows, jobs, feedback = validate(root)
    parts = {}
    for mode in MODES:
        cache = read_json(run / f'eval-{mode}.json')
        require(cache['plan'] == digest(run / 'jobs.json'), 'stale features')
        parts[mode] = cache['data']
    age = read_json(run / 'age.json')
    require(age['revision'] == age_screen.REVISION and age['model'] == age_screen.MODEL,
            'age estimator changed')
    arms = arms_for(root, rows, jobs, feedback, parts)
    summary = {}
    for name, records in arms.items():
        for r in records:
            r['age_group'] = age_screen.band(r['brief_age'])
        enrich(records, parts, 'old-' if name == 'baseline' else 'new-', age['estimates'])
        summary[name] = summarize(records)
    require(c.tally(arms['baseline']) == c.tally(rows) and all(
        b['presentation'] == r['presentation'] for b, r in zip(arms['baseline'], rows, strict=True)),
        'M2.7 presentation replay failed')
    summary['effects_vs_baseline'] = {name: bootstrap(arms['baseline'], arms[name])
                                      for name in ARMS[1:]}
    summary['matched_seed_count'] = {
        name: sum(b['seed'] == r['seed'] for b, r in zip(arms['baseline'], arms[name], strict=True))
        for name in ARMS[1:]}
    summary['changed_by_selector'] = sum(b['clip'] != r['clip'] for b, r in
                                         zip(arms['standard'], arms['selected'], strict=True))
    summary['prior_feedback'] = {}
    for choice in ('M2.7', 'M2.6', 'tie', 'neither'):
        summaries = {}
        for name in ('baseline', 'selected'):
            group = [r for r in arms[name] if r['prior_choice'] == choice]
            if group:
                summaries[name] = dict(**age_metrics(group), delivery=sum(r['pace_ok'] for r in group),
                                       presentation=sum(r['presentation'] == 'aligned' for r in group))
        summary['prior_feedback'][choice] = summaries
    for name in ARMS[1:]:
        for r, s in zip(arms['baseline'], arms[name], strict=True):
            require(p.slot(r) == p.slot(s) and r['letter'] == s['letter'], 'unpaired result')
    for cid in sorted({r['character'] for r in rows}):
        for field in ('technical_flag', 'medium_edits'):
            totals = [sum(r[field] for r in arms[name] if r['character'] == cid)
                      for name in ('standard', 'selected')]
            require(totals[0] == totals[1], 'technical or transcript guardrail failed')
    c.write(run / 'paired-private.json', arms)
    c.write(run / 'comparison.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=(*MODES, 'report', 'validate'))
    parser.add_argument('--root', type=Path, default=Path('runs'))
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    if args.mode == 'validate':
        validate(args.root)
    elif args.mode == 'report':
        report(args.root)
    else:
        extract(args.root, args.mode, args.checkpoint, args.wait)


if __name__ == '__main__':
    main()
