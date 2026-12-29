"""M2.9. Turn verified, private slot preferences into bounded voice directions."""
from math import log2
from statistics import median

from .pilot import digest
from .preprocess import require
from .similarity import read_json

SCOPE = 'private_local_adaptive_auditions'
VERSIONS = ('M2.7', 'M2.8')
OPTIONS = (*VERSIONS, 'tie', 'neither')
ISSUES = ('Age', 'Personality', 'Presentation', 'Pitch', 'Too similar',
          'Pronunciation', 'Audio quality', 'Other')
PITCH = {'lower': 'a comfortably low, resonant pitch', 'center': 'a natural conversational pitch',
         'lift': 'a lightly raised, clear speaking pitch'}
TIMING = {'slow': 'unhurried', 'steady': 'even', 'quick': 'brisk'}


def answers(card, letter):
    result = {}
    for field in ('picks', 'age', 'personality', 'reason'):
        item = card[field].get(letter)
        if item is None and field != 'picks':
            result[field + '_choice' if field == 'age' else field] = None
            continue
        require(item and item['hiddenAtChoice'] is True and item['previouslyRevealed'] is False
                and item['choice'] in (ISSUES if field == 'reason' else OPTIONS), 'invalid choice')
        result[field + '_choice' if field == 'age' else field] = item['choice']
    return result


def preferred(pair, entry):
    if entry['reason'] == 'Pitch' or entry['picks'] == 'neither':
        return []
    return [r['hz'] for version, r in zip(VERSIONS, pair, strict=True)
            if entry['picks'] in ('tie', version) and r['hz'] and r['presentation'] != 'mismatch']


def bounds(base, anchors, own, register, feedback):
    """Shrink a listener-selected pitch toward the prior presentation pool."""
    def shift(values):
        return max(-4, min(4, 12 * log2(median(values) / base))) if values else 0

    center = .60 * shift(anchors)
    if own:
        offset = .65 * shift(own) + .35 * center
    elif feedback['reason'] == 'Pitch' or feedback['picks'] == 'neither':
        offset = center - (1 if register == 'high' else 0)
    else:
        offset = center + {'low': -2, 'middle': 0, 'high': 1}[register]
    offset = max(-4, min(4, offset))
    label = 'lower' if offset < -1 else 'lift' if offset > 1 else 'center'
    hz = [round(base * 2 ** ((offset + d) / 12), 2) for d in (-4, 0, 4)]
    return dict(pitch=label, low=hz[0], center=hz[1], high=hz[2])


def bind(root, export):
    doc = read_json(export)
    require(doc['schema'] == 'kao2koe.private28' and len(doc['review']) == 24, 'wrong review')
    data = read_json(root / 'm2.8/paired-private.json')
    tables = [{(x['character'], x['letter']): x for x in data[k]} for k in ('baseline', 'selected')]
    require(len(tables[0]) == 72 and tables[0].keys() == tables[1].keys(), 'wrong comparators')
    bases = {t: median(x['hz'] for x in data['selected'] if x['target'] == t and
                       x['presentation'] == 'aligned' and x['hz']) for t in ('F', 'M')}
    out = {}
    for card in doc['review']:
        cid = card['id']
        require(cid not in out and len(card['pairs']) == 3 and set(card['picks']) == set('ABC')
                and {p['letter'] for p in card['pairs']} == set('ABC'), 'invalid trio')
        out[cid] = {}
        anchors, items = [], []
        for p in card['pairs']:
            letter = p['letter']
            pair = [t.pop((cid, letter)) for t in tables]
            versions = {v['version']: v['sha256'] for v in p['versions']}
            require(len(p['versions']) == 2 and set(versions) == set(VERSIONS), 'invalid versions')
            for version, record in zip(VERSIONS, pair, strict=True):
                path = root / version.lower() / 'audio' / (record['clip'] + '.wav')
                require(versions[version] == record['sha256'] == digest(path), 'review master changed')
            feedback = answers(card, letter)
            own = preferred(pair, feedback)
            anchors.extend(own)
            items.append((pair[1], feedback, own))
        for row, feedback, own in items:
            limits = bounds(bases[row['target']], anchors, own, row['register'], feedback)
            out[cid][row['direction']] = dict(letter=row['letter'], age=row['brief_age'], role=row['role'],
                                               tempo=row['tempo'], **limits, **feedback)
    require(not tables[0] and not tables[1], 'missing comparisons')
    return out


def design(target, entry, language):
    from .casting import ALTERNATIVES, STYLES
    roles = {v[0] for v in [*STYLES.values(), *ALTERNATIVES.values()]} | {'understated and conversational'}
    age = entry['age']
    require(target in ('F', 'M') and type(age) is int and 18 <= age <= 99 and entry['role'] in roles
            and entry['pitch'] in PITCH and entry['tempo'] in TIMING
            and 40 <= entry['low'] < entry['center'] < entry['high'] <= 500, 'invalid brief')
    noun = 'woman' if target == 'F' else 'man'
    emphasis = entry['reason'] == 'Age' or entry['age_choice'] in ('neither', 'M2.7')
    if age >= 60:
        age_line = f'An elderly {noun} aged {age}, a seasoned senior voice with gently weathered resonance.'
        detail = 'Subtle age in the vowels and a measured breath.'
    elif age >= 40:
        age_line = f'A middle-aged {noun} aged {age}, a mature adult voice with full, settled resonance.'
        detail = 'Grounded, assured phrasing.'
    else:
        age_line = f'A young adult {noun} aged {age}, a youthful clear voice with supple articulation.'
        detail = 'Fresh, easy vowel transitions.'
    tone = 'clear close studio speech' if language == 'en' else 'natural speech'
    if entry['reason'] == 'Audio quality':
        tone = 'smooth, clean, fully voiced studio speech with precise consonants'
    delivery = f"{entry['role']}, {TIMING[entry['tempo']]} {tone}"
    return ' '.join(filter(None, [age_line, detail if emphasis else '',
                                 f"Use {PITCH[entry['pitch']]}.", delivery.capitalize() + '.']))
