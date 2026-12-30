"""Original visual-only briefs. Order is the canonical order of every output."""
from hashlib import sha256
import json

MODEL = 'Qwen/Qwen-Image'
REVISION = '75e0b4be04f60ec59a75f475837eced720f823b6'
WIDTH, HEIGHT, STEPS, CFG = 768, 960, 30, 4.0
SEEDS = (3301, 3302, 3303)
STYLES = {
    'anime': 'Japanese anime key art of an adult, precise ink outlines and two-tone cel shading. Adult facial proportions and proportionate eyes.',
    'realistic': 'Photorealistic studio photograph of a fictional adult, 85mm lens, natural skin texture, lifelike eyes, detailed individual hair strands.',
}
FRAME = ('Single centered head and shoulders portrait, facing the camera at eye level. '
         'Keep the entire head, hair and both ears inside the frame with a margin above. '
         'Even soft frontal light. Solid warm pale grey seamless background. '
         'Plain fabric, uninterrupted clean image extending edge to edge, empty corners.')
NEGATIVE = ('watermark, logo, corner stamp, caption, signature, text, letters, badge, label, '
            'frame, border, collage, extra people, duplicate features, cropped head, child, teenager')

# Age, adult role, face and expression, then four independently reviewable cues.
BRIEFS = {
    '01': (27, 'woman', 'Rounded adult face, gentle closed-mouth smile',
           'short copper bob with straight bangs', 'freckles across the nose',
           'gold star hair clip on the viewer left', 'dark teal collared jacket'),
    '02': (32, 'man', 'Angular jaw, calm focused expression',
           'short black curls', 'thick round black glasses',
           'a small silver hoop earring', 'mustard yellow hooded sweatshirt'),
    '03': (63, 'woman', 'High cheekbones, fine smile lines, assured expression',
           'uniformly silver hair swept into a high bun, the entire bun is silver too',
           'narrow red rectangular glasses', 'pearl stud earrings', 'dark plum turtleneck'),
    '04': (68, 'man', 'Broad face, deep forehead lines, gentle half smile',
           'bald crown', 'dense white full beard covering both cheeks, jaw and chin',
           'a distinct shaved notch in one eyebrow, a visible vertical gap through the brow hairs',
           'dark teal collared jacket'),
    '05': (28, 'woman', 'Long oval face, thoughtful expression',
           'asymmetrical wavy copper bob with side part', 'thick white oval eyeglasses',
           'blue hoop earrings', 'dark teal collared jacket'),
    '06': (34, 'man', 'Round cheeks, easy smile',
           'short black curls', 'square tortoiseshell glasses',
           'thick dark handlebar moustache', 'mustard yellow hooded sweatshirt'),
    '07': (65, 'woman', 'Broad face, fine forehead lines, serious expression',
           'silver twin braids falling over the shoulders', 'red round glasses',
           'large gold hoop earrings', 'dark plum turtleneck'),
    '08': (66, 'man', 'Long face, deep smile lines, open smile',
           'bald crown', 'white moustache with clean-shaven chin',
           'thin round blue glasses', 'dark teal collared jacket'),
    '09': (39, 'woman', 'Square jaw, deep brown skin, direct calm gaze',
           'short black curly afro', 'orange fabric headband',
           'chunky gold hoop earrings', 'ivory ribbed sweater'),
    '10': (40, 'woman', 'Heart-shaped face, deep brown skin, friendly gaze',
           'long black box braids', 'bright orange rectangular glasses',
           'gold triangle earrings', 'ivory ribbed sweater'),
    '11': (51, 'man', 'Wide jaw, tan skin, crow’s feet, stern expression',
           'long straight dark hair tied in a high topknot', 'bushy black eyebrows',
           'a salt-and-pepper goatee', 'burgundy mandarin collar shirt'),
    '12': (53, 'man', 'Narrow jaw, tan skin, crow’s feet, kind smile',
           'slicked back salt-and-pepper hair', 'rimless oval glasses',
           'a long narrow black moustache', 'burgundy mandarin collar shirt'),
    '13': (25, 'woman', 'Pointed chin, composed expression',
           'lilac pixie haircut', 'dark purple lipstick',
           'long silver crescent moon earrings', 'black biker jacket'),
    '14': (26, 'woman', 'Rounded cheeks, soft smile',
           'long lilac hair in two low ponytails', 'straight blunt bangs',
           'a wide black choker', 'black biker jacket'),
    '15': (29, 'man', 'Sharp jaw, olive skin, easy grin',
           'short platinum blond buzz cut', 'dark thick eyebrows',
           'black circular plug earrings', 'cobalt blue crew neck sweatshirt'),
    '16': (31, 'man', 'Oval face, olive skin, serious gaze',
           'platinum blond pompadour with short sides', 'black rectangular glasses',
           'a dark chin goatee', 'cobalt blue crew neck sweatshirt'),
    '17': (48, 'woman', 'Strong jaw, smile lines, wistful gaze',
           'chin length jet black blunt bob', 'one prominent white streak through the fringe',
           'red lipstick', 'olive green blazer'),
    '18': (47, 'woman', 'High cheekbones, smile lines, steady gaze',
           'short swept back black hair', 'white cat eye glasses',
           'long red tassel earrings', 'olive green blazer'),
    '19': (58, 'man', 'Dark brown skin, wide cheeks, weathered face, broad smile',
           'short grey coiled hair', 'thin gold aviator glasses with clear lenses',
           'thick white moustache', 'burnt orange knit sweater'),
    '20': (59, 'man', 'Dark brown skin, narrow face, forehead creases, solemn gaze',
           'shoulder length grey dreadlocks', 'navy blue knit beanie',
           'full grey beard', 'burnt orange knit sweater'),
    '21': (72, 'woman', 'Deep laugh lines, soft chin, delighted expression',
           'fluffy white curls', 'large round navy glasses',
           'pearl necklace', 'sky blue cardigan'),
    '22': (74, 'woman', 'Deep creases, prominent cheekbones, quiet smile',
           'white hair in a single side braid', 'red silk scarf tied around the neck',
           'red stud earrings', 'sky blue cardigan'),
    '23': (42, 'man', 'Fair skin, angular nose, thin smile',
           'wavy ginger hair with a side part', 'freckles across the cheeks',
           'a thick ginger beard', 'forest green polo shirt'),
    '24': (43, 'man', 'Fair skin, round face, neutral expression',
           'short spiky ginger hair', 'round green glasses',
           'ginger horseshoe moustache', 'forest green polo shirt'),
}
RIVALS = [('01', '05'), ('02', '06'), ('03', '07'), ('04', '08')] + [
    (f'{i:02}', f'{i+1:02}') for i in range(9, 25, 2)]


def maturity(age):
    if age < 35:
        return 'Young adult with smooth skin and a smooth forehead.'
    if age < 50:
        return 'Adult in midlife with subtle natural expression lines.'
    if age < 60:
        return 'Middle-aged adult with visible lines at the eyes.'
    return 'Older adult with visible wrinkles at the eyes and forehead.'


def prompt(key, style):
    age, role, face, *cues = BRIEFS[key]
    subject = f'One {age}-year-old adult {role}. {maturity(age)} {face}.'
    return ' '.join([STYLES[style], subject, *[cue[0].upper()+cue[1:]+'.' for cue in cues], FRAME])


def jobs():
    return [dict(brief=key, style=style, seed=seed, file=f'{key}-{style}-{seed}.png',
                 prompt=prompt(key, style)) for key in BRIEFS for style in STYLES for seed in SEEDS]


def plan():
    return dict(model=MODEL, revision=REVISION, width=WIDTH, height=HEIGHT, steps=STEPS,
                true_cfg_scale=CFG, negative_prompt=NEGATIVE, synthetic=True, jobs=jobs())


def fingerprint(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
