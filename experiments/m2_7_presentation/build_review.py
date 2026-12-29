"""Build offline comparisons and an optional private archive of the selected WAVs."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import random
import re
import subprocess
import zipfile

from kao2koe.pilot import digest
from kao2koe.presentation import validate_run
from kao2koe.similarity import read_json

VERSIONS = ('baseline', 'selected')
NAMES = ('M2.6', 'M2.7')


def ffmpeg(*args):
    return subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-nostats', *args],
                          capture_output=True, check=True)


def levels(path):
    log = ffmpeg('-i', str(path), '-af', 'ebur128=peak=true', '-f', 'null', '-').stderr.decode()
    summary = log.split('Summary:')[-1]
    return (float(re.search(r'I:\s*([-\d.]+) LUFS', summary)[1]),
            float(re.search(r'Peak:\s*([-\d.]+) dBFS', summary)[1]))


def encode(path, offset):
    result = ffmpeg('-loglevel', 'error', '-i', str(path), '-af', f'volume={offset:.2f}dB',
                    '-ac', '1', '-ar', '48000', '-codec:a', 'libmp3lame', '-b:a', '128k',
                    '-f', 'mp3', '-')
    return 'data:audio/mpeg;base64,' + base64.b64encode(result.stdout).decode()


def previews(pair):
    values = [levels(file) for file in pair]
    target = min([-21] + [loudness - peak - 2 for loudness, peak in values])
    return [encode(path, target - loudness) for path, (loudness, _) in zip(pair, values, strict=True)]


def build(root, destination, archive=False):
    validate_run(root)
    folders = [root / 'm2.5', root / 'm2.7']
    comparison = read_json(folders[1] / 'paired-private.json')
    candidates = [{r['clip']: r for r in read_json(f / 'candidates.json')['candidates']} for f in folders]
    cards, files, records = {}, [], []
    options = []
    for before, after in zip(*(comparison[k] for k in VERSIONS), strict=True):
        cid, letter = before['character'], before['letter']
        if any(before[k] != after[k] for k in ('character', 'letter', 'direction', 'target', 'rank')):
            raise ValueError('Invalid pair')
        if cid not in cards:
            img = (folders[0] / 'views' / cid / 'original.png').read_bytes()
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
            if digest(wav) != source['sha256'] or source['direction'] != row['direction']:
                raise ValueError('Master changed')
            paths.append(wav)
            card['line'] = source['line']
            rec = dict(version=NAMES[i], **row, seed=source['seed'], sha256=source['sha256'],
                       technical_flag=source['technical_flag'])
            records.append(rec)
            pair['voices'].append(rec.copy())
        files.append(paths)
        options.append(pair)
        card['pairs'].append(pair)
    if len(cards) != 24 or any([p['letter'] for p in c['pairs']] != list('ABC') for c in cards.values()):
        raise ValueError('Expected 24 A/B/C panels')
    flips = [True, False] * 36
    random.Random(2700).shuffle(flips)
    with ThreadPoolExecutor(3) as pool:
        for pair, audio, flip in zip(options, pool.map(previews, files), flips, strict=True):
            for voice, preview in zip(pair['voices'], audio, strict=True):
                voice['audio'] = preview
            pair['flip'] = flip
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / 'Kao2Koe-M2.7.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    if archive:
        with zipfile.ZipFile(destination / 'Kao2Koe-M2.7-WAV.zip', 'w') as z:
            for row, paths in zip(records[1::2], files, strict=True):
                z.write(paths[1], f"{row['character']}/{row['letter']}.wav")
            z.writestr('manifest.json', json.dumps(dict(synthetic=True, scope='Private local playback',
                                                         recordings=records[1::2]), indent=2))
    payload = json.dumps(list(cards.values()), ensure_ascii=False).replace('<', '\\u003c')
    html = Path(__file__).with_name('review.html').read_text(encoding='utf-8')
    (destination / 'Kao2Koe-M2.7.html').write_text(html.replace('/*PRIVATE_DATA*/[]', payload),
                                                   encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs'))
    parser.add_argument('--destination', type=Path, default=Path('runs/m2.7'))
    parser.add_argument('--archive', action='store_true')
    args = parser.parse_args()
    build(args.root, args.destination, args.archive)
