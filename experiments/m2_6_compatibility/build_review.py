"""Re-use the private, self-contained M2.5 player payload without transcoding."""
import argparse
import csv
import json
from pathlib import Path


def build(player, results, destination):
    raw = player.read_text(encoding='utf-8').split('const data=', 1)[1]
    cards = json.JSONDecoder().raw_decode(raw)[0]
    rows = json.loads((results / 'm2.6/private.json').read_text())
    masters = json.loads((results / 'm2.5/candidates.json').read_text())['candidates']
    hashes = {r['clip']: r['sha256'] for r in masters}
    by_letter = {(r['character'], r['letter']): r for r in rows}
    if len(cards) != 24 or len(by_letter) != 72:
        raise ValueError('Incomplete pilot')
    for c in cards:
        for letter, v in zip('ABC', c['voices'], strict=True):
            row = by_letter.pop((c['id'], letter))
            if v['clip'] != row['clip'] or v['sha256'] != hashes[v['clip']]:
                raise ValueError('Wrong recording or A/B/C order')
            c.update(target=row['target'], age=row['brief_age'])
            v['row'] = row
    html = Path(__file__).with_name('review.html').read_text(encoding='utf-8')
    payload = json.dumps(cards, ensure_ascii=False).replace('<', '\\u003c')
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'Kao2Koe-M2.6.html').write_text(
        html.replace('/*PRIVATE_DATA*/[]', payload), encoding='utf-8')
    with (destination / 'Kao2Koe-M2.6.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('--root', type=Path, default=Path('runs'))
    parser.add_argument('--destination', type=Path, default=Path('runs/m2.6'))
    args = parser.parse_args()
    build(args.player, args.root, args.destination)
