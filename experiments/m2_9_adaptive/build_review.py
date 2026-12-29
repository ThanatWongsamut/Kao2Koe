"""Build offline comparisons and an optional private archive of the selected WAVs."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import random
import zipfile

from kao2koe.pilot import digest
from kao2koe.previews import pcm_previews
from kao2koe.adaptive_results import validate, metrics
from kao2koe.similarity import read_json

VERSIONS = ('baseline', 'selected')
NAMES = ('M2.8', 'M2.9')


def build(root, destination, archive=False):
    validate(root)
    folders = [root / 'm2.8', root / 'm2.9']
    comparison = read_json(folders[1] / 'paired-private.json')
    candidates = [{r['clip']: r for r in read_json(folders[0] / 'selection.json')['trials']},
                  {r['clip']: r for r in read_json(folders[1] / 'selection.json')['trials']}]
    cards, files, records = {}, [], []
    options = []
    for before, after in zip(*(comparison[k] for k in VERSIONS), strict=True):
        cid, letter = before['character'], before['letter']
        if any(before[k] != after[k] for k in ('character', 'letter', 'direction', 'target', 'rank')):
            raise ValueError('Invalid pair')
        if cid not in cards:
            img = (root / 'm2.5' / 'views' / cid / 'original.png').read_bytes()
            cards[cid] = dict(id=cid, language=before['language'], domain=before['domain'],
                              age=before['brief_age'], target=before['target'], pairs=[],
                              image='data:image/png;base64,' + base64.b64encode(img).decode())
        card = cards[cid]
        pair = dict(letter=letter, direction=before['direction'], rank=before['rank'],
                    register=before['register'], voices=[])
        paths = []
        for i, row in enumerate((before, after)):
            source = candidates[i][row['clip']]
            wav = folders[i] / 'audio' / source['file']
            if (digest(wav) != source['sha256'] or row['sha256'] != source['sha256']
                    or source['direction'] != row['direction'] or row['seed'] != source['seed']):
                raise ValueError('Master changed')
            paths.append(wav)
            card['line'] = source['line']
            rec = dict(version=NAMES[i], **row)
            records.append(rec)
            pair['voices'].append(rec.copy())
        files.append(paths)
        options.append(pair)
        card['pairs'].append(pair)
    if len(cards) != 24 or any([p['letter'] for p in c['pairs']] != list('ABC') for c in cards.values()):
        raise ValueError('Expected 24 A/B/C panels')
    order = [True, False] * 12
    random.Random(2900).shuffle(order)
    flips = [flip for flip in order for _ in range(3)]
    with ThreadPoolExecutor(3) as pool:
        for pair, audio, flip in zip(options, pool.map(pcm_previews, files), flips, strict=True):
            for voice, preview in zip(pair['voices'], audio, strict=True):
                voice['audio'] = preview
            pair['flip'] = flip
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / 'Kao2Koe-M2.9.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    panel_rows = []
    for cid, card in cards.items():
        row = dict(character=cid, age=card['age'], domain=card['domain'], language=card['language'])
        for arm, prefix in [('baseline', 'M28'), ('fixed_seed', 'fixed'), ('standard', 'standard'),
                            ('selected', 'M29')]:
            group = [r for r in comparison[arm] if r['character'] == cid]
            summary = metrics(group)
            for key in ('mean_error', 'band_matches', 'delivery', 'inside', 'above', 'below', 'pitch_uncertain', 'english_low_hf', 'aligned',
                        'mismatch', 'uncertain', 'ecapa_mean', 'wavlm_mean', 'small'):
                row[prefix + '_' + key] = summary[key]
        panel_rows.append(row)
    with (destination / 'Kao2Koe-M2.9-characters.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(panel_rows[0]))
        writer.writeheader()
        writer.writerows(panel_rows)
    audit = read_json(folders[1] / 'english-private.json')
    for r in comparison['selected']:
        if r['language'] == 'en':
            audit.append(dict(version='M2.9', quality_flag=r['issue'] == 'Audio quality',
                              **{k: r[k] for k in audit[0] if k in r}))
    with (destination / 'Kao2Koe-M2.9-English.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(sorted(audit, key=lambda r: (r['character'], r['letter'], r['version'])))
    if archive:
        for arm, suffix in [('selected', 'WAV'), ('standard', 'standard-WAV')]:
            tracks = comparison[arm]
            with zipfile.ZipFile(destination / f'Kao2Koe-M2.9-{suffix}.zip', 'w') as z:
                for row in tracks:
                    path = folders[1] / 'audio' / candidates[1][row['clip']]['file']
                    if digest(path) != row['sha256']:
                        raise ValueError('Changed archive master')
                    z.write(path, f"{row['character']}/{row['letter']}.wav")
                z.writestr('manifest.json', json.dumps(dict(synthetic=True, scope='Private local playback',
                                                             policy=arm, recordings=tracks), indent=2))
    payload = json.dumps(list(cards.values()), ensure_ascii=False).replace('<', '\\u003c')
    html = Path(__file__).with_name('review.html').read_text(encoding='utf-8')
    (destination / 'Kao2Koe-M2.9.html').write_text(html.replace('/*PRIVATE_DATA*/[]', payload),
                                                   encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs'))
    parser.add_argument('--destination', type=Path, default=Path('runs/m2.9'))
    parser.add_argument('--archive', action='store_true')
    args = parser.parse_args()
    build(args.root, args.destination, args.archive)
