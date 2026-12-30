"""M3.5 controls. The Colab bundle places the exact M3.4 design beside this module."""
if __package__:
    from ..m3_4_cast import design as base
else:
    import cast34 as base

MODEL, REVISION, SEEDS = base.MODEL, base.REVISION, base.SEEDS
WIDTH, HEIGHT, STEPS, CFG = base.WIDTH, base.HEIGHT, base.STEPS, base.CFG
NEGATIVE, fingerprint = base.NEGATIVE, base.fingerprint
REAL = ('01', '03', '04', '12', '14', '24')
ANIME = ('15', '16', '23')
ARMS = ('omitpos', 'omitneg', 'omitboth', 'photo')
SHORT_NEGATIVE = NEGATIVE[NEGATIVE.index('frame, border'):]
SHORT_FRAME = base.FRAME.split('Plain fabric,')[0] + 'Plain fabric.'
PHOTO = 'Natural color portrait photograph of a fictional adult.'
# Zero-based cue index in the original brief. Keep the original as the scoring target.
EDITS = {
    'bun': ('03', 0, 'Snow silver hair, a large silver-white ball of hair on top of her head in a high bun'),
    'brow': ('04', 2, 'One split eyebrow with a wide shaved strip of bare skin separating two distinct tufts of eyebrow hair'),
    'beard': ('04', 1, 'A thick snowy white beard grows high on both cheeks from the sideburns down to the chin'),
    'chin': ('08', 1, 'White moustache only on his upper lip, smooth bare skin on his chin and jaw'),
    'lenses': ('12', 1, 'Small horizontally oval clear eyeglass lenses with exposed glass edges and a tiny metal nose bridge'),
    'pixie': ('13', 0, 'Very short lilac pixie cut with cropped sides above both ears, wispy short bangs and exposed neck'),
    'streak': ('17', 1, 'One broad pure white stripe of hair from the roots to the tips of her black bangs above one eye'),
    'horseshoe': ('24', 2, 'Ginger moustache shaped like an upside down U, two long straight vertical strips descend past the mouth to the jaw'),
}


def panels():
    yield 'replay', '01', 'realistic'
    for key in REAL:
        for arm in ARMS:
            yield arm, key, 'realistic'
    for key in ANIME:
        yield 'omitboth', key, 'anime'
    for arm, (key, _, _) in EDITS.items():
        for style in base.STYLES:
            yield arm, key, style


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Expected one occurrence of ' + old)
    return text.replace(old, new)


def prompts(arm, key, style):
    positive, negative = base.prompt(key, style), NEGATIVE
    if arm in ('omitpos', 'omitboth'):
        positive = replace_once(positive, base.FRAME, SHORT_FRAME)
    if arm in ('omitneg', 'omitboth'):
        negative = SHORT_NEGATIVE
    if arm == 'photo':
        positive = replace_once(positive, base.STYLES[style], PHOTO)
    if arm in EDITS:
        subject, index, cue = EDITS[arm]
        if key != subject:
            raise ValueError('Incorrect character')
        original = base.BRIEFS[key][3+index]
        positive = replace_once(positive, original[0].upper()+original[1:]+'.', cue+'.')
    elif arm not in ARMS and arm != 'replay':
        raise ValueError('Unknown arm')
    return positive, negative


def jobs():
    result = []
    for arm, key, style in panels():
        prompt, negative = prompts(arm, key, style)
        for seed in SEEDS:
            result.append(dict(brief=f'{arm}-{key}', arm=arm, key=key, style=style, seed=seed,
                               prompt=prompt, negative=negative, file=f'{arm}-{key}-{style}-{seed}.png',
                               control=f'{key}-{style}-{seed}.png'))
    return result


def plan():
    return dict(model=MODEL, revision=REVISION, width=WIDTH, height=HEIGHT, steps=STEPS,
                true_cfg_scale=CFG, baseline=fingerprint(base.plan()), synthetic=True, jobs=jobs())
