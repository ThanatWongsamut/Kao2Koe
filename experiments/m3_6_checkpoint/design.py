"""Exactly the distinct cases in the M3.5 review, using the 2512 release."""
if __package__:
    from ..m3_5_prompts import design as prior
else:
    import prompts35 as prior

MODEL = 'Qwen/Qwen-Image-2512'
OWN_WEIGHTS = True
REVISION = '25468b98e3276ca6700de15c6628e51b7de54a26'
WIDTH, HEIGHT, STEPS, CFG = prior.WIDTH, prior.HEIGHT, prior.STEPS, prior.CFG
SEEDS, NEGATIVE, fingerprint = prior.SEEDS, prior.NEGATIVE, prior.fingerprint


def jobs():
    changes = [j for j in prior.jobs() if j['arm'] != 'replay']
    controls = {j['control'] for j in changes}
    items = [dict(j, key=j['brief'], arm='control', negative=NEGATIVE) for j in prior.base.jobs()
             if j['file'] in controls]
    for job in items + changes:
        # The historical filename references the exact matching original, never a different prompt.
        job.update(control=job['file'], file='v2-'+job['file'], brief='v2-'+job['brief'])
    return items + changes


def plan():
    return dict(model=MODEL, revision=REVISION, width=WIDTH, height=HEIGHT, steps=STEPS,
                true_cfg_scale=CFG, baseline=fingerprint(prior.plan()), synthetic=True, jobs=jobs())
