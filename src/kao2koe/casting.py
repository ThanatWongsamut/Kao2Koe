"""M2.8 private review to controlled VoxCPM2 directions. No learned parameters."""
from .preprocess import require

# Personality is a performance instruction, not a trait inferred from a face.
# Each slot retains its requested register. Pace labels are analyst annotations.
STYLES = {
    'velvet': ('patient and reassuring', 'slow'),
    'granite': ('resolute and protective', 'slow'),
    'hush': ('reserved and thoughtful', 'slow'),
    'pulse': ('bold and outgoing', 'quick'),
    'linen': ('friendly and approachable', 'steady'),
    'precision': ('focused and matter-of-fact', 'steady'),
    'wry': ('playfully skeptical', 'quick'),
    'glow': ('kind and composed', 'steady'),
    'spark': ('enthusiastic and daring', 'quick'),
    'breeze': ('gentle and reflective', 'slow'),
    'chime': ('poised and attentive', 'steady'),
    'reed': ('curious and mischievous', 'quick'),
}
ALTERNATIVES = {
    'low': ('quietly confident', 'a dark resonant textured tone with slow, deliberate emphasis', 'slow'),
    'middle': ('sincere and grounded', 'dry clear speech, steady conversational timing and restrained emphasis', 'steady'),
    'high': ('alert and good-humored', 'a bright forward ring with quick nimble speech and playful emphasis', 'quick'),
}
REGISTERS = {'low': 'low-pitched', 'middle': 'mid-range', 'high': 'higher-pitched'}


def consume(review, rows, hashes):
    """Join on card, letter and both version digests. Never put notes in prompts."""
    require(review['schema'] == 'kao2koe.private27', 'expected a M2.7 review')
    expected = {(r['character'], r['letter']): r for r in rows}
    require(len(expected) == len(rows) == 72 and len(review['review']) == 24, 'missing comparisons')
    result = {}
    for card in review['review']:
        cid = card['id']
        require(cid not in result and set(card['picks']) == set('ABC') and len(card['pairs']) == 3,
                'bad character or incomplete choices')
        result[cid] = {}
        for p in card['pairs']:
            letter = p['letter']
            key = (cid, letter)
            require(key in expected, 'unknown or repeated comparison')
            r = expected.pop(key)
            actual = {v['version']: v['sha256'] for v in p['versions']}
            require(len(p['versions']) == 2 and actual == hashes[key] and set(actual) == {'M2.6', 'M2.7'},
                    'version or recording changed')
            pick = card['picks'][letter]
            require(pick['choice'] in ('M2.6', 'M2.7', 'tie', 'neither')
                    and pick['hiddenAtChoice'] is True, 'need a complete hidden-label review')
            result[cid][r['direction']] = dict(age=r['brief_age'], choice=pick['choice'], letter=letter)
    require(not expected, 'incomplete review')
    return result


def style(direction, register, choice):
    require(choice in ('M2.6', 'M2.7', 'tie', 'neither'), 'invalid comparison')
    if choice == 'neither':
        return ALTERNATIVES[register]
    if choice == 'M2.6':
        return 'understated and conversational', 'a natural relaxed tone with even timing', 'steady'
    role, tempo = STYLES[direction]
    return role, None, tempo


def design(direction, target, entry):
    age, choice = entry['age'], entry['choice']
    require(type(age) is int and 18 <= age <= 99 and target in ('F', 'M'), 'invalid adult brief')
    register = direction['register']
    role, delivery, _ = style(direction['id'], register, choice)
    noun = 'woman' if target == 'F' else 'man'
    age_tone = ('young adult' if age < 40 else 'middle-aged' if age < 60 else 'older adult')
    identity = f'An adult {noun}, {age} years old. A distinctly {age_tone} voice.'
    if choice == 'M2.6':
        return f'{identity} A {REGISTERS[register]} voice, {role}, with {delivery}.'
    if choice == 'tie':
        return f'{identity} {direction["voice"]} Sound {role}.'
    if choice == 'M2.7':
        return f'{identity} Sound {role}. {direction["voice"]}'
    return f'{identity} Sound {role}. A {REGISTERS[register]} voice with {delivery}.'


def bind(root, review):
    """Validate the M2.7 exports against the original records and audio."""
    from .pilot import digest
    from .similarity import read_json

    d = read_json(root / 'm2.7/paired-private.json')
    hashes = {}
    for name, version, source in [('baseline', 'M2.6', 'm2.5'), ('selected', 'M2.7', 'm2.7')]:
        saved = read_json(root / source / 'candidates.json')['candidates']
        files = {v['clip']: v for v in saved}
        for row in d[name]:
            cid, letter = row['character'], row['letter']
            rec = files[row['clip']]
            require(rec['character'] == cid and rec['direction'] == row['direction']
                    and rec['sha256'] == digest(root / source / 'audio' / rec['file']),
                    'changed M2.7 review master')
            hashes.setdefault((cid, letter), {})[version] = rec['sha256']
    return consume(read_json(review), d['selected'], hashes)
