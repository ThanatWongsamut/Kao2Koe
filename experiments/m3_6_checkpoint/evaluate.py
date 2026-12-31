"""Compare verified images with the frozen M3.5 review. Emit counts only."""
import json
from pathlib import Path
import sys

from ..m3_3_portraits.evaluate import require
from ..m3_4_cast.selection import passes
from ..m3_5_prompts.evaluate import compare
from . import design as d, review


def ratings(old, new):
    def read(root):
        return json.loads((root/'blind/review.json').read_text())

    return review.prior.decode(read(old)) | review.decode(read(new))


def report(rows):
    jobs = d.jobs()
    expected = {j[field] for j in jobs for field in ['file', 'control']}
    require(len(expected) == 2*len(jobs) and set(rows) == expected, 'incomplete matched set')

    def subset(**conditions):
        return [j for j in jobs if all(j[k] == value for k, value in conditions.items())]

    def paired(group):
        result = compare(group, rows)
        return dict(original=result.pop('control'), qwen_2512=result.pop('variant'), **result)

    by_style = {style:paired(subset(style=style)) for style in d.prior.base.STYLES}
    by_seed = {str(seed):paired(subset(seed=seed)) for seed in d.SEEDS}
    arms = {}
    for arm in sorted({j['arm'] for j in jobs}):
        for style in d.prior.base.STYLES:
            group = subset(arm=arm, style=style)
            if group:
                arms.setdefault(arm, {})[style] = paired(group)

    targets = {}
    for arm, (_, index, _) in d.prior.EDITS.items():
        targets[arm] = {style:compare(subset(arm=arm, style=style), rows, index)['target']
                        for style in d.prior.base.STYLES}
    trials = [x for styles in targets.values() for x in styles.values()]
    totals = {k:sum(t[k] for t in trials) for k in trials[0]}
    edited = [j for j in jobs if j['arm'] in targets]
    changes = [paired(subset(key=key)) for key in sorted({j['key'] for j in jobs})]
    delta = [c['pass_gained']-c['pass_lost'] for c in changes]

    def relaxed(field):
        return sum(passes(dict(row, corner_mark=row['corner_mark'] and not row['uncertain']))
                   for row in (rows[j[field]] for j in jobs))

    # Supplementary diagnostic. Keep the original quality and cue checks.
    no_mark_rule = {name:dict(row, corner_mark=False) for name, row in rows.items()}
    sensitivity = compare(jobs, no_mark_rule)
    ignoring = dict(original=sensitivity['control']['passed'], qwen_2512=sensitivity['variant']['passed'],
                    gained=sensitivity['pass_gained'], lost=sensitivity['pass_lost'])
    return dict(all_cases=paired(jobs), controls=paired(subset(arm='control')),
                passes_ignoring_marks=ignoring,
                briefs_by_pass_change=dict(improved=sum(x>0 for x in delta), tied=delta.count(0),
                                           worse=sum(x<0 for x in delta)),
                passes_if_uncertain_clean=dict(original=relaxed('control'), qwen_2512=relaxed('file')),
                by_style=by_style, by_seed=by_seed, attributes=dict(**paired(edited), target=totals),
                targets=targets, by_prompt=arms)


def evaluate(controls, old, new):
    base, previous = review.prior.load(controls, old)[1]
    panels = review.load(new)[1]
    fields = ('gpu','dtype','packages','python','cpu_blocks')
    require(all(base[0][k] == previous[0][k] for k in fields), 'mixed baseline')
    require(panels[0]['dtype'] == previous[0]['dtype'] == 'bfloat16', 'precision changed')
    return dict(plan=d.fingerprint(d.plan()), baseline=d.plan()['baseline'], batches=len(panels),
                generation_seconds=round(sum(p['seconds'] for p in panels), 2),
                runtime={k:panels[0][k] for k in fields},
                runtime_differences=[k for k in fields if panels[0][k] != previous[0][k]],
                **report(ratings(old, new)))


if __name__ == '__main__':
    print(json.dumps(evaluate(*map(Path, sys.argv[1:])), indent=2))
