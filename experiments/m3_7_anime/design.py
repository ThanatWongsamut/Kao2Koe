"""Apply the revised TV anime prompt to every anime case from M3.6."""
if __package__:
    from ..m3_6_checkpoint import design as baseline
else:
    import checkpoint36 as baseline

MODEL, REVISION = baseline.MODEL, baseline.REVISION
WEIGHT_SOURCE = baseline
WIDTH, HEIGHT, STEPS, CFG = baseline.WIDTH, baseline.HEIGHT, baseline.STEPS, baseline.CFG
SEEDS, fingerprint = baseline.SEEDS, baseline.fingerprint
ORIGINAL = baseline.prior.base.STYLES['anime']
PREFIX = ('A single frame from a modern Japanese 2D TV anime. '
          'Thin, clean contour lines. Flat colors with one crisp cel-shadow tone. '
          'Expressive anime eyes, a simple nose and mouth, and a few fine lines to show age. '
          'Draw the hair in grouped locks with broad, simple highlights.')
EXTRA = ('heavy black outlines, cross-hatching, dense pen strokes, etched skin texture, '
         'sculpted facial shadows, individually rendered hair strands, glossy 3D rendering')
NEGATIVE = baseline.NEGATIVE + ', ' + EXTRA


def jobs():
    result = []
    for old in baseline.jobs():
        if old['style'] != 'anime':
            continue
        if not old['prompt'].startswith(ORIGINAL + ' '):
            raise ValueError('Unexpected original style')
        result.append(dict(old, brief='tv-'+old['brief'], file='tv-'+old['file'],
                           control=old['file'], prompt=PREFIX+old['prompt'][len(ORIGINAL):],
                           negative=old['negative']+', '+EXTRA))
    return result


def plan():
    return dict(model=MODEL, revision=REVISION, width=WIDTH, height=HEIGHT, steps=STEPS,
                true_cfg_scale=CFG, baseline=fingerprint(baseline.plan()), synthetic=True, jobs=jobs())
