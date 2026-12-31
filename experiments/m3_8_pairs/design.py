"""M3.8 cast in M3.4 order. Render only cases without an exact archive match."""
if __package__:
    from ..m3_7_anime import design as tv
else:
    import anime37 as tv

photo = tv.baseline
cast = photo.prior.base
WEIGHT_SOURCE = photo
MODEL, REVISION = photo.MODEL, photo.REVISION
WIDTH, HEIGHT, STEPS, CFG = photo.WIDTH, photo.HEIGHT, photo.STEPS, photo.CFG
SEEDS, NEGATIVE, fingerprint = photo.SEEDS, photo.NEGATIVE, photo.fingerprint


def signature(job):
    return tuple(job[k] for k in ('style','prompt','negative','seed'))


def candidates():
    lookup = {}
    for label, spec, style in [('m3.6',photo,'realistic'),('m3.7',tv,'anime')]:
        for old in spec.jobs():
            if old['arm']=='control' and old['style']==style:
                lookup[signature(old)] = (label,old['file'])
    result = []
    for j in cast.jobs():
        if j['style']=='anime':
            if not j['prompt'].startswith(tv.ORIGINAL+' '):
                raise ValueError('unexpected anime prompt')
            j.update(prompt=tv.PREFIX+j['prompt'][len(tv.ORIGINAL):], negative=tv.NEGATIVE)
        else:
            j.update(negative=photo.NEGATIVE)
        source, name = lookup.get(signature(j), ('m3.8',j['file']))
        result.append(dict(j,source=source,source_file=name))
    return result


def jobs():
    return [j for j in candidates() if j['source']=='m3.8']


def plan():
    return dict(model=MODEL,revision=REVISION,width=WIDTH,height=HEIGHT,steps=STEPS,true_cfg_scale=CFG,
                synthetic=True, sources={name:fingerprint(spec.plan()) for name,spec in
                                         [('m3.6',photo),('m3.7',tv)]}, candidates=candidates())
