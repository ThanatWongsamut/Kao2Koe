"""Paired descriptive counts. No image paths, individual scores or identities in results."""
import json
from pathlib import Path
import sys
from ..m3_4_cast.selection import counts, load_review, passes
from . import design as d
from .review import decode, load


def summary(rows):
    return dict(**counts(rows), uncertain=sum(r.get('uncertain', False) for r in rows))


def compare(jobs, rows, index=None):
    prior = [rows[j['control']] for j in jobs]
    revised = [rows[j['file']] for j in jobs]
    pairs = list(zip(prior, revised, strict=True))
    result = dict(control=summary(prior), variant=summary(revised),
                  cleared=sum(a['corner_mark'] and not b['corner_mark'] for a,b in pairs),
                  introduced=sum(b['corner_mark'] and not a['corner_mark'] for a,b in pairs),
                  pass_gained=sum(not passes(a) and passes(b) for a,b in pairs),
                  pass_lost=sum(passes(a) and not passes(b) for a,b in pairs))
    if index is not None:
        grades = [(a['ratings'][index], b['ratings'][index]) for a,b in pairs]
        result['target'] = dict(before=sum(a=='Y' for a,b in grades), after=sum(b=='Y' for a,b in grades),
                                gained=sum(a!='Y' and b=='Y' for a,b in grades),
                                lost=sum(a=='Y' and b!='Y' for a,b in grades),
                                other_clear_lost=sum(a['ratings'][k]=='Y' and b['ratings'][k]!='Y'
                                                     for a,b in pairs for k in range(4) if k!=index))
    return result


def report(rows, archived):
    changed = [j for j in d.jobs() if j['arm']!='replay']
    originals = sorted({j['control'] for j in changed})
    checks = dict(original=summary([archived[f] for f in originals]),
                  shuffled=summary([rows[f] for f in originals]),
                  mark_disagreements=sum(rows[f]['corner_mark']!=archived[f]['corner_mark'] for f in originals),
                  cue_disagreements=sum(a!=b for f in originals for a,b in
                                        zip(rows[f]['ratings'], archived[f]['ratings'], strict=True)))
    corners, features = {}, {}
    for style, arms in [('realistic', d.ARMS), ('anime', ['omitboth'])]:
        corners[style] = {}
        for arm in arms:
            jobs = [j for j in changed if j['arm']==arm and j['style']==style]
            result = compare(jobs, rows)
            for name, field in [('control','control'), ('variant','file')]:
                result[name]['marks_by_seed'] = {
                    str(seed): sum(rows[j[field]]['corner_mark'] for j in jobs if j['seed']==seed)
                    for seed in d.SEEDS}
            net = []
            for key in sorted({j['key'] for j in jobs}):
                group = compare([j for j in jobs if j['key']==key], rows)
                net.append(group['cleared']-group['introduced'])
            result.update(briefs_improved=sum(v>0 for v in net), briefs_worse=sum(v<0 for v in net))
            corners[style][arm] = result
    for arm, (_, index, _) in d.EDITS.items():
        features[arm] = {style:compare([j for j in changed if j['arm']==arm and j['style']==style], rows, index)
                         for style in d.base.STYLES}
    # Count cue tests, not independent portraits. Two edits share brief 04.
    trials = [group for pair in features.values() for group in pair.values()]
    totals = {k:sum(t['target'][k] for t in trials) for k in trials[0]['target']}
    totals.update(tests=sum(t['variant']['images'] for t in trials),
                  passes_before=sum(t['control']['passed'] for t in trials),
                  passes_after=sum(t['variant']['passed'] for t in trials))
    return dict(controls=checks, treatments=summary([rows[j['file']] for j in changed]),
                attribute_trials=totals,
                corners=corners, attributes=features)


def evaluate(old, new):
    images, (before, after) = load(old, new)
    archived = {r['file']:r for r in load_review(old)['records']}
    form = json.loads((new/'blind/review.json').read_text())
    rows = decode(form)
    fields = ('gpu','dtype','packages','python','cpu_blocks')
    replay = [j for j in d.jobs() if j['arm']=='replay']
    same = sum(images[j['file']].tobytes()==images[j['control']].tobytes() for j in replay)
    return dict(plan=d.fingerprint(d.plan()), baseline=d.plan()['baseline'], batches=len(after),
                generated=len(d.jobs()), generation_seconds=round(sum(p['seconds'] for p in after),2),
                runtime={k:after[0][k] for k in fields},
                runtime_matches=all(before[0][k]==after[0][k] for k in fields),
                replay_pixel_matches=same, **report(rows, archived))


if __name__ == '__main__':
    print(json.dumps(evaluate(*map(Path, sys.argv[1:])), indent=2))
