"""M3.1 offline source audit. Output only aggregate counts, never samples or identifiers."""
import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile

import numpy as np
import soundfile as sf

INDEX = '8a64df0aa38cc72ab113ebaf33e6a143e652c9ebb8b27987a75c4abb41591b8c'
SHARDS = (
    '637006215a3b2aad9013530244551d5ece7f955fa49ba248a79e3da69b117830',
    '3122f431030c7fb38a56aca0f2e2a3a4b50237f6263bef2fa33974ab9782ccc4',
    'a37de17d0e8eecb3038c8db376a8d2918175bd2280018aa9375ee5aaa8971b96',
)
VARIANTS = ('orig', 'sidon', 'cbx')


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify(path, expected):
    with path.open('rb') as f:
        check(hashlib.file_digest(f, 'sha256').hexdigest() == expected, 'source digest mismatch')
    return path


def load_index(root):
    import pyarrow.parquet as pq
    rows = pq.read_table(verify(root / 'metadata.parquet', INDEX)).to_pylist()
    check(len(rows) == len({r['cid'] for r in rows}) == 6064, 'unexpected index')
    return rows


def members(root, rows, variants):
    for shard, expected in enumerate(SHARDS):
        ids = {r['cid'] for r in rows if r['source'] == 'char' and r['shard'] == shard}
        wanted = {f'{key}.{v}.mp3': (key, v) for key in ids for v in variants}
        seen = set()
        with tarfile.open(verify(root / f'voices-{shard:04}.tar', expected), 'r:') as archive:
            for member in archive:
                if member.name not in wanted:
                    continue
                check(member.name not in seen and member.isfile() and 0 < member.size <= 8000000,
                      'unexpected member')
                seen.add(member.name)
                yield (*wanted[member.name], archive.extractfile(member).read())
        check(seen == wanted.keys(), 'incomplete shard')


def decode(blob):
    audio, rate = sf.read(io.BytesIO(blob), dtype='float32', always_2d=True)
    check(len(audio) and np.isfinite(audio).all(), 'invalid audio')
    return audio, rate


def language(root, rows, checkpoint):
    from kao2koe.speech_check import SMALL, load_model, audio, decoding, mx
    from scipy.signal import resample_poly
    mx.set_cache_limit(550 * 1024**2)
    model = load_model(checkpoint, SMALL)
    counts, confident, pending = Counter(), Counter(), []

    def score():
        encoded = model.encoder(mx.stack(pending).astype(mx.float16))
        _, results = decoding.detect_language(model, encoded)
        for probs in results:
            code = max(probs, key=probs.get)
            counts[code] += 1
            if probs[code] >= .9:
                confident[code] += 1
        pending.clear()

    for _, _, blob in members(root, rows, ['orig']):
        samples, rate = decode(blob)
        divisor = math.gcd(rate, 16000)
        x = resample_poly(samples.mean(axis=1), 16000//divisor, rate//divisor)
        mel = audio.log_mel_spectrogram(audio.pad_or_trim(mx.array(np.pad(x, (8000, 0)))))
        pending.append(mel)
        if len(pending) == 6:
            score()
    if pending:
        score()
    check(counts.total() == 1336, 'wrong detection count')
    return dict(top=counts, top_at_least_090=confident)


def quantiles(values):
    return [round(float(x), 3) for x in np.quantile(values, [.1, .5, .9])]


def measure(blob):
    samples, rate = decode(blob)
    rms = np.sqrt(np.mean(samples.astype(float)**2))
    near = np.abs(samples) >= .9999
    consecutive = bool(np.any(near[:-2] & near[1:-1] & near[2:]))
    return dict(three_near=consecutive, seconds=len(samples)/rate, rate=rate, channels=samples.shape[1],
                peak=float(np.max(np.abs(samples))), rms_dbfs=20*math.log10(max(rms, 1e-12)),
                pcm=hashlib.sha256(samples.astype('<f4').tobytes()).digest())


def quality(items):
    return dict(clips=len(items), rates=Counter(str(r['rate']) for r in items),
                mono=sum(r['channels'] == 1 for r in items),
                duplicate_pcm_excess=len(items)-len({r['pcm'] for r in items}),
                duration_seconds=quantiles([r['seconds'] for r in items]),
                total_hours=round(sum(r['seconds'] for r in items)/3600, 3),
                under_3s=sum(r['seconds'] < 3 for r in items),
                under_5s=sum(r['seconds'] < 5 for r in items),
                rms_dbfs=quantiles([r['rms_dbfs'] for r in items]),
                quiet=sum(r['rms_dbfs'] < -40 for r in items),
                three_near=sum(r['three_near'] for r in items),
                peak_ge_one=sum(r['peak'] >= 1 for r in items))


def laion(root, rows):
    summary = {}
    for source in sorted({r['source'] for r in rows}):
        group = [r for r in rows if r['source'] == source]
        summary[source] = dict(rows=len(group), languages=Counter(r['language'] or 'missing' for r in group),
                               labels=Counter(r['gender'] or 'missing' for r in group),
                               age_strings=len({r['age'] for r in group if r['age']}),
                               best=Counter(r['best_version'] for r in group),
                               dnsmos_orig=quantiles([r['dnsmos_orig'] for r in group]))
    char = {row['cid']: row for row in rows if row['source'] == 'char'}
    results = {v: {} for v in VARIANTS}
    for key, v, blob in members(root, rows, VARIANTS):
        results[v][key] = measure(blob)
    check(all(a.keys() == char.keys() for a in results.values()), 'missing character recordings')
    by_variant = {k: quality(list(a.values())) for k, a in results.items()}
    by_variant['card_best'] = quality([results[r['best_version']][key] for key, r in char.items()])
    prefixes = Counter(k.split('_')[0] for k in char)
    return dict(index=summary, character_audio=by_variant, distinct_k_prefixes=len(prefixes),
                repeated_prefixes=sum(n > 1 for n in prefixes.values()))


def crema(tree):
    check(tree['sha'] == '1658cd342dff90010aa843eaeebd53610a08b1dc' and not tree['truncated'],
          'unexpected CREMA-D tree')
    def stems(folder, suffix):
        return {Path(x['path']).stem for x in tree['tree'] if x['path'].startswith(folder+'/')
                and x['path'].endswith(suffix) and x['type'] == 'blob'}
    audio, video = stems('AudioWAV', '.wav'), stems('VideoFlash', '.flv')
    pairs = audio & video
    actors = Counter(name.split('_')[0] for name in pairs)
    return dict(audio=len(audio), video=len(video), matched=len(pairs), actors=len(actors),
                min_pairs=min(actors.values()), max_pairs=max(actors.values()),
                unmatched=len(audio ^ video))


def animation(root):
    import pyarrow.parquet as pq
    path = verify(root/'ta-metadata.parquet',
                  '0a013edc898d3a5d382104beb92752c4b4b54c419061063171ae70aa382ba447')
    rows = pq.read_table(path).to_pylist()
    tree = json.loads((root/'ta.json').read_text())
    check(tree['sha'] == 'd1e554cede78d0830349e1fbfb19f7e2a011460b', 'wrong TA revision')
    paths = {v['rfilename'] for v in tree['siblings']
             if v['rfilename'].endswith('.mp4')}
    check(len(rows) == len(paths) == len({r['clip_id'] for r in rows})
          and paths == {r['file_name'] for r in rows}, 'video manifest mismatch')
    refs = Counter(r['ref_id'] for r in rows)
    languages = {ref: set() for ref in refs}
    for r in rows:
        languages[r['ref_id']].add(r['language'])
    return dict(clips=len(rows), refs=len(refs), languages=Counter(r['language'] for r in rows),
                refs_one_clip=sum(n == 1 for n in refs.values()),
                refs_multilingual=sum(len(s) > 1 for s in languages.values()),
                estimated_snr=quantiles([r['snr'] for r in rows]),
                estimated_vqa=quantiles([r['vqa_score'] for r in rows]),
                padded=sum(bool(r['pad_left'] or r['pad_right']) for r in rows),
                hours=round(sum(r['duration_sec'] for r in rows)/3600, 3))


def compact(s):
    import unicodedata
    return ''.join(unicodedata.normalize('NFKC', s).split())


def link(rows, concepts):
    names, by_text = {}, {}
    indices = set()
    scripts = Counter()
    for r in rows:
        i = r['persona_index']
        check(0 <= i < len(concepts) and r['persona_id'] == f'persona_{i:03}', 'invalid persona')
        key = i, r['utterance_index']
        check(key not in indices, 'duplicate utterance key')
        indices.add(key)
        name = compact(r['persona_name'])
        check(name and name == names.setdefault(i, name), 'ambiguous persona')
        if r['utterance_text']:
            scripts[i, compact(r['utterance_text'])] += 1
            by_text.setdefault(compact(r['utterance_text']), set()).add(i)
    totals = Counter(r['persona_index'] for r in rows)
    refs = Counter(r['persona_index'] for r in rows if r['utterance_category'] == 'reference')
    return dict(rows=len(rows), personas=len(names), unique_names=len(set(names.values())),
                name_in_concept=sum(name in compact(concepts[i]['concept']) for i, name in names.items()),
                positional_id_equals_internal=sum(i == concepts[i]['_row_index'] for i in names),
                one_reference=sum(refs[i] == 1 for i in names),
                categories=Counter(r['utterance_category'] for r in rows),
                blank_text=Counter(r['utterance_category'] for r in rows if not r['utterance_text']),
                distinct_persona_scripts=len(scripts),
                min_scripts_per_persona=min(Counter(i for i, _ in scripts).values()),
                max_script_repeat=max(scripts.values()),
                shared_texts=sum(len(ids) > 1 for ids in by_text.values()),
                distinct_texts=len(by_text), min_rows=min(totals.values()), max_rows=max(totals.values()))


def japanese(root):
    import pyarrow.parquet as pq
    parent = verify(root/'personas.jsonl',
                    'c8a5528a7e228b53af7293b5a4d8724e0a67645fd7a9fa5c2ff110c8dac4bcb6')
    concepts = [json.loads(line) for line in parent.read_text().splitlines()]
    meta = json.loads((root/'ja.json').read_text())
    check(meta['sha'] == 'f2221e7044df45647f279bc4d5bbc54370547372', 'wrong Japanese revision')
    fields = [r['name'] for r in meta['cardData']['dataset_info']['features'] if r['name'] != 'audio']
    rows, samples = [], []
    for i in range(25):
        original = root/'data'/f'train-{i:05}-of-00025.parquet'
        path = original if original.exists() else root/'ja-meta'/f'{i:02}.parquet'
        shard = pq.read_table(path, columns=fields).to_pylist()
        rows.extend(shard)
        if i in (0, 12, 24):
            sample = (pq.ParquetFile(original).read_row_group(0) if original.exists()
                      else pq.read_table(root/f'qa-{i:02}.parquet'))
            check(sample.select(fields).to_pylist() == shard[:100], 'wrong audio subsample')
            for item in sample.to_pylist():
                samples.append((item['persona_index'], item['utterance_category'],
                                measure(item['audio']['bytes'])))
    result = link(rows, concepts)
    result['declared_rows'] = meta['cardData']['dataset_info']['splits'][0]['num_examples']
    result['sample_personas'] = len({i for i, _, _ in samples})
    for label, is_ref in [('sample_references', True), ('sample_lines', False)]:
        result[label] = quality([s for _, category, s in samples if (category == 'reference') == is_ref])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--small', type=Path, help='only run the optional language check')
    args = parser.parse_args()
    root = args.root
    rows = load_index(root)
    if args.small:
        report = language(root, rows, args.small)
    else:
        report = dict(laion=laion(root, rows), crema=crema(json.loads((root/'crema.json').read_text())),
                      aituber=japanese(root), talking_avatar=animation(root))
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
