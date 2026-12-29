"""M3.3 original synthetic portrait design. No private source material."""
from hashlib import sha256
import json

MODEL = 'Qwen/Qwen-Image'
REVISION = '75e0b4be04f60ec59a75f475837eced720f823b6'
SEEDS = (3301, 3302, 3303)
WIDTH, HEIGHT = 768, 960
STEPS, CFG = 30, 4.0
STYLES = {
    'anime': ('Hand-drawn Japanese anime character portrait, crisp ink outlines, expressive '
              'eyes, clean two-tone cel shading, flat painted colors.'),
    'realistic': ('Photorealistic studio portrait of a fictional adult, lifelike anatomy, '
                  'natural skin texture, individual hair strands, 85mm portrait lens.'),
}
BRIEFS = {
    '01': ('A 27-year-old adult woman with a rounded face and a gentle closed-mouth smile. '
           'She has a short copper bob with straight bangs, freckles across her nose, '
           'a gold star hair clip and a dark teal collared jacket.',
           ['copper bob with bangs', 'freckles', 'gold star hair clip', 'teal jacket']),
    '02': ('A 32-year-old adult man with an angular jaw and a calm, focused expression. '
           'He has short black curls, thick round black glasses, a small silver hoop earring '
           'and a mustard-yellow hooded sweatshirt.',
           ['short black curls', 'round black glasses', 'silver hoop earring', 'mustard hoodie']),
    '03': ('A 63-year-old woman with high cheekbones, fine smile lines and an assured expression. '
           'She has silver hair swept into a high bun, narrow red rectangular glasses, '
           'pearl stud earrings and a dark plum turtleneck sweater.',
           ['silver hair in a bun', 'red rectangular glasses', 'pearl studs', 'plum turtleneck']),
    '04': ('A 68-year-old man with a broad face, deep forehead lines and a friendly half smile. '
           'He has a bald head, a full neatly trimmed white beard, a small notch in one eyebrow '
           'and a dark teal collared jacket.',
           ['bald head', 'full white beard', 'eyebrow notch', 'teal jacket']),
}
FRAME = ('One subject, centered, looking directly at the viewer, head and shoulders, '
         'entire hairstyle visible with space above the head. Plain warm light-gray backdrop, '
         'soft light from the left. No text, logos, borders or other people.')
NEGATIVE = 'text, watermark, signature, multiple people, cropped head, duplicate features'


def jobs():
    return [dict(brief=key, style=style, seed=seed, file=f'{key}-{style}-{seed}.png',
                 prompt=' '.join([prefix, brief, FRAME]))
            for key, (brief, _) in BRIEFS.items() for style, prefix in STYLES.items() for seed in SEEDS]


def plan():
    return dict(model=MODEL, revision=REVISION, width=WIDTH, height=HEIGHT, steps=STEPS,
                true_cfg_scale=CFG, negative_prompt=NEGATIVE, synthetic=True, jobs=jobs())


def fingerprint(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


if __name__ == '__main__':
    print(fingerprint(plan()), len(jobs()), 'planned portraits')
