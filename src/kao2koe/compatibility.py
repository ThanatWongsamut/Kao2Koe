"""M2.6 offline screening for the fixed synthetic audition pilot."""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from .benchmark import DESIGN, LANGUAGES, VOICES, similarities
from .encoders import frozen_inputs, load_ecapa
from .pilot import digest
from .similarity import load_encoder, read_json

SCOPE = 'private_local_compatibility_including_presentation'
FILES = ('m2.1/manifest.json', 'm2.5/descriptions.json', 'm2.5/candidates.json',
         'm2.5/verification.json')
MODELS = ('ecapa', 'wavlm')
REGISTERS = ('low', 'middle', 'high')


def inputs(root, folder):
    approval = read_json(folder / 'verification.json')
    if (approval['scope'] != SCOPE or not approval['reviewer'] or not approval['evidence']
            or approval['files'] != {f: digest(root / f) for f in FILES}):
        raise ValueError('Review scope or changed inputs before running')
    manifest, descriptions, selections, parent = [read_json(root / f) for f in FILES]
    if (parent['source_manifest'] != approval['files'][FILES[0]]
            or parent['id'] != approval['parent'] or parent['assets'] != approval['assets']
            or manifest['rights']['h3_derived'] or manifest['rights']['source_kind'] != 'synthetic_text_only'):
        raise ValueError('Invalid synthetic source chain')
    chars = {r['character_id']: r for r in manifest['characters']}
    choices = {r['character_id']: r['choices'] for r in descriptions['cases']}
    clips = {r['clip']: r for r in selections['candidates']}
    panels = {p['character']: p['selected'] for p in selections['panels']}
    if (set(chars) != set(approval['assets']) or set(chars) != set(panels)
            or set(chars) != set(choices)
            or any(len(x) != 24 for x in (chars, manifest['characters'], descriptions['cases'], selections['panels']))
            or len(clips) != 72 or len(selections['candidates']) != 72
            or len({r['sha256'] for r in clips.values()}) != 72):
        raise ValueError('Require the original 24 trios')
    lines = read_json(DESIGN)['lines']
    rows, audio = [], {}
    for cid, keys in sorted(panels.items()):
        c = chars[cid]
        if (not re.fullmatch(r'K[0-9]+', cid) or c['sha256'] != approval['assets'][cid]
                or c['sha256'] != digest(root / 'm2.5/originals' / f'{cid}.png')
                or c['domain'] not in ('anime', 'realistic') or c['split'] != 'development'
                or len(choices[cid]) != 3 or len(keys) != 3 or sorted(clips[k]['rank'] for k in keys) != [1, 2, 3]
                or {d['register'] for d in choices[cid]} != set(REGISTERS)):
            raise ValueError('Bad character or trio')
        [(role, age)] = re.findall(r'fictional (woman|man) aged ([0-9]+)', c['prompt'])
        target = 'F' if role == 'woman' else 'M'
        order = keys.copy()
        random.Random('Kao2Koe25' + cid).shuffle(order)
        for letter, k in zip('ABC', order, strict=True):
            r = clips[k]
            d = choices[cid][r['rank'] - 1]
            lang = c['audition_language']
            path = root / 'm2.5/audio' / f'{k}.wav'
            if (not re.fullmatch(r'K[0-9]+_[123]_[123]', k) or k in audio or r['character'] != cid
                    or r['language'] != lang or r['domain'] != c['domain'] or r['direction'] != d['id']
                    or r['prompt'] != d['prompts'][lang] or r['line'] != lines[lang]
                    or path.name != r['file'] or digest(path) != r['sha256']):
                raise ValueError('Unmatched take or direction')
            y, rate = sf.read(path)
            if (rate != 48000 or y.ndim != 1 or not np.isfinite(y).all()
                    or not np.isclose(len(y) / rate, r['seconds'])):
                raise ValueError('Invalid master')
            audio[k] = y
            rows.append(dict(character=cid, domain=c['domain'], language=lang, target=target,
                             brief_age=int(age), letter=letter, clip=k, rank=r['rank'],
                             direction=d['id'], register=d['register'], seconds=r['seconds'],
                             asr_review=bool(r['small_edits'] or r['medium_edits'])))
    return rows, audio


def pitches(audio):
    import librosa
    from scipy.signal import resample_poly

    result = {}
    for key, y in audio.items():
        signal = resample_poly(y, 1, 3)
        estimates = []
        for window, ceiling in ((1024, 500), (2048, 600)):
            f0, voiced, _ = librosa.pyin(signal, sr=16000, fmin=60, fmax=ceiling,
                                         frame_length=window, hop_length=160)
            valid = f0[voiced & np.isfinite(f0)]
            estimates.append(round(float(np.median(valid)), 2) if len(valid) >= 20 else None)
        a, b = estimates
        reliable = a and b and abs(12 * np.log2(a / b)) <= 1 and a < 490
        result[key] = dict(hz=a if reliable else None, short_hz=a, long_hz=b)
    return result


def extract(root, audio, mode, checkpoint):
    if mode == 'pitch':
        return pitches(audio)
    grid = frozen_inputs(root / 'grid')
    control = {k: v for k, v in grid.items() if '_' in k}
    encoder = load_ecapa(checkpoint, True) if mode == 'ecapa' else load_encoder(checkpoint, True)
    scores = similarities({**control, **audio}, encoder)
    return {key: {k: row[k] for k in control} for key, row in scores.items()}


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=(*MODELS, 'pitch', 'report'))
    parser.add_argument('--root', default=Path('runs'), type=Path)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    folder = args.root / 'm2.6'
    rows, audio = inputs(args.root, folder)
    version = digest(folder / 'verification.json')
    if args.mode != 'report':
        data = extract(args.root, audio, args.mode, args.checkpoint)
        write(folder / f'{args.mode}.json', dict(verification=version, data=data))
    else:
        parts = {}
        for mode in (*MODELS, 'pitch'):
            cached = read_json(folder / f'{mode}.json')
            if cached['verification'] != version:
                raise ValueError('Stale cache')
            parts[mode] = cached['data']
        report(rows, parts, folder)


def group(voice):
    # M1.3 written voice designs, not annotations of how they sound.
    return 'F' if voice[-1] in '12' else 'M'


def margin(scores, lang, omit=None):
    def mean(label):
        values = [scores[f'{voice}_{lang}'] for voice in VOICES
                  if voice[:2] != omit and group(voice) == label]
        if not all(np.isfinite(values)):
            raise ValueError('Nonfinite score')
        return float(np.mean(values))

    return mean('F') - mean('M')


def consensus(values):
    if min(values) > 0:
        return 'F'
    if max(values) < 0:
        return 'M'
    return '?'


def outcome(prediction, target):
    if prediction == '?':
        return 'uncertain'
    return 'aligned' if prediction == target else 'mismatch'


def check_controls(parts, lang):
    # Every probe excludes all four voices from its own reference language.
    counts = Counter()
    for v in VOICES:
        deltas = {m: margin(parts[m][f'{v}_{lang}'], lang, v[:2]) for m in MODELS}
        for m, d in deltas.items():
            counts[m] += int(consensus([d]) == group(v))
        counts[outcome(consensus(deltas.values()), group(v))] += 1
    return {k: counts[k] for k in (*MODELS, 'aligned', 'mismatch', 'uncertain')}


def pace(rows):
    targeted = dict(hush='slow', breeze='slow', velvet='slow', pulse='quick', spark='quick')
    for lang in LANGUAGES:
        subset = [r for r in rows if r['language'] == lang]
        median = float(np.median([r['seconds'] for r in subset]))
        for r in subset:
            intent = targeted.get(r['direction'])
            ratio = r['seconds'] / median
            actual = 'slow' if ratio > 1.05 else 'quick' if ratio < 0.95 else 'near median'
            r['pace_target'] = intent
            r['line_median_seconds'] = round(median, 3)
            r['pace_check'] = ('unscored' if not intent else 'uncertain' if actual == 'near median'
                               else 'aligned' if actual == intent else 'off')


def score_trio(trio, parts):
    for row in trio:
        key, lang = row['clip'], row['language']
        votes = []
        for model in MODELS:
            scores = parts[model][key]
            comparisons = [margin(scores, lang, omit) for omit in (None, *LANGUAGES)]
            row[model + '_delta'] = round(comparisons[0], 6)
            row[model + '_group'] = consensus(comparisons)
            votes.extend(comparisons)
        row['full_pool'] = consensus([votes[0], votes[4]])
        row['proxy'] = consensus(votes)
        row['presentation'] = outcome(row['proxy'], row['target'])
        row.update(parts['pitch'][key])
    # Low/middle/high are relative to the other two options in this panel.
    by_register = sorted(trio, key=lambda r: REGISTERS.index(r['register']))
    for index, r in enumerate(by_register):
        if any(t['hz'] is None for t in trio):
            r['register_check'] = 'uncertain'
            continue
        distances = [12 * np.log2(r['hz'] / t['hz']) for t in trio if t != r]
        r['register_check'] = ('uncertain' if min(map(abs, distances)) < 0.5 else
                               'aligned' if sum(d > 0 for d in distances) == index else 'off')
    eligible = [r for r in trio if r['presentation'] == 'aligned']
    pool = [r for r in eligible if r['register_check'] == 'aligned'] or eligible
    first = min(pool, key=lambda r: (r['pace_check'] == 'off', r['rank'])) if pool else None
    for r in trio:
        r['listen_first'] = r is first


def tally(rows):
    trios = [[r for r in rows if r['character'] == cid] for cid in sorted({r['character'] for r in rows})]
    counts = Counter(r['presentation'] for r in rows)
    return dict(characters=len(trios), clips=len(rows),
                aligned=counts['aligned'], mismatch=counts['mismatch'], uncertain=counts['uncertain'],
                rank1_aligned=sum(r['rank'] == 1 and r['presentation'] == 'aligned' for r in rows),
                rank1_mismatch=sum(r['rank'] == 1 and r['presentation'] == 'mismatch' for r in rows),
                has_alignment=sum(any(r['presentation'] == 'aligned' for r in t) for t in trios),
                all_mismatch=sum(all(r['presentation'] == 'mismatch' for r in t) for t in trios),
                has_both=sum(any(r['presentation'] == r['register_check'] == 'aligned' for r in t)
                             for t in trios),
                ordered_trios=sum(all(r['register_check'] == 'aligned' for r in t) for t in trios),
                register_aligned=sum(r['register_check'] == 'aligned' for r in rows),
                register_uncertain=sum(r['register_check'] == 'uncertain' for r in rows))


def permutation(rows, first_only=False):
    from itertools import combinations

    # Exact conditional null. Reassign whole briefs within the six matched blocks.
    if first_only:
        rows = [r for r in rows if r['rank'] == 1]
    histogram = Counter({0: 1})
    for domain in ('anime', 'realistic'):
        for lang in LANGUAGES:
            block = [r for r in rows if r['domain'] == domain and r['language'] == lang]
            ids = sorted({r['character'] for r in block})
            expected = 2 if first_only else 6
            if len(ids) != 4 or Counter(r['target'] for r in block) != {'M': expected, 'F': expected}:
                raise ValueError('Unbalanced briefs')
            scores = [sum(r['proxy'] == ('F' if r['character'] in female else 'M')
                          for r in block) for female in combinations(ids, 2)]
            updated = Counter()
            for score, n in histogram.items():
                for addition in scores:
                    updated[score + addition] += n
            histogram = updated
    total = sum(histogram.values())
    observed = sum(r['presentation'] == 'aligned' for r in rows)
    return dict(assignments=total, observed=observed, mean=sum(s * n for s, n in histogram.items()) / total,
                at_least_observed=sum(n for s, n in histogram.items() if s >= observed))


def report(rows, parts, folder):
    pace(rows)
    for cid in sorted({r['character'] for r in rows}):
        score_trio([r for r in rows if r['character'] == cid], parts)
    summary = dict(overall=tally(rows), pace=Counter(r['pace_check'] for r in rows), permutation=permutation(rows),
                   rank1_permutation=permutation(rows, first_only=True),
                   controls={lang: check_controls(parts, lang) for lang in LANGUAGES},
                   full_pool=Counter(outcome(r['full_pool'], r['target']) for r in rows),
                   missing_pitch=sum(r['hz'] is None for r in rows),
                   rank1_and_register=sum(r['rank'] == 1 and r['presentation'] == 'aligned'
                                          and r['register_check'] == 'aligned' for r in rows))
    for field in ('language', 'domain', 'target'):
        summary[field] = {k: tally([r for r in rows if r[field] == k]) for k in sorted({r[field] for r in rows})}
    summary['register'] = {}
    for reg in REGISTERS:
        subset = [r for r in rows if r['register'] == reg]
        summary['register'][reg] = dict(proxy=Counter(r['proxy'] for r in subset),
                                        median_hz=round(float(np.median([r['hz'] for r in subset
                                                                        if r['hz'] is not None])), 1))
    write(folder / 'private.json', rows)
    write(folder / 'summary.json', summary)


if __name__ == '__main__':
    main()
