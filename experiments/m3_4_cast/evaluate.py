"""Score a complete cast without tuning the visual choices on retrieval."""
from pathlib import Path
import argparse
import json
import numpy as np
from experiments.m3_3_portraits import evaluate as base
from . import design as d
from .selection import load_review, passes, select, report


def retrieval(x, rival, exclude_seed=False, passing_pairs=None):
    """Rank the query against every other-style gallery. Ties lose."""
    x = base.normalize(np.asarray(x, dtype=float))
    n, styles, seeds, _ = x.shape
    base.require(styles == 2 and n >= 2 and len(rival) == n, 'incorrect gallery')
    target = x[:, ::-1]
    if exclude_seed:
        base.require(seeds > 1, 'need additional seeds')
        gallery = base.normalize(target.sum(axis=2, keepdims=True) - target)
        scores = np.einsum('bsid,csid->bsic', x, gallery)
    else:
        gallery = base.normalize(target.mean(axis=2))
        scores = np.einsum('bsid,csd->bsic', x, gallery)
    truth = np.arange(n)[:, None, None, None]
    matched = np.take_along_axis(scores, truth, axis=3)[..., 0]
    other = np.where(np.eye(n, dtype=bool)[:, None, None, :], -np.inf, scores)
    hardest = other.max(axis=-1)
    similar = np.take_along_axis(scores, np.array(rival)[:, None, None, None], axis=3)[..., 0]
    correct = matched > hardest
    result = dict(queries=int(correct.size), roles=n, top1=int(correct.sum()),
                by_query_style=correct.sum(axis=(0, 2)).tolist(),
                beat_rival=int((matched > similar).sum()),
                matched=round(float(matched.mean()), 5), rival=round(float(similar.mean()), 5),
                nearest_wrong=round(float(hardest.mean()), 5),
                margin=round(float((matched-hardest).mean()), 5))
    if passing_pairs is not None:
        # Use all 24 competitors even when counting only the passing queries.
        keep = np.asarray(passing_pairs, dtype=bool)
        base.require(seeds == 1 and keep.shape == (n,), 'incorrect pair mask')
        both = correct.all(axis=(1, 2))
        result['both_directions'] = int(both.sum())
        result['passing_pairs'] = dict(pairs=int(keep.sum()), top1=int(correct[keep].sum()),
                                       both_directions=int(both[keep].sum()))
    return result


def scores(x, indices, passing_pairs=None):
    keys = list(d.BRIEFS)
    rivals = {a:b for pair in d.RIVALS for a,b in (pair, pair[::-1])}
    rivals = [keys.index(rivals[k]) for k in keys]
    base.require(x.shape[:3] == (24, 2, 3), 'expected 24 paired trios')
    choice = np.take_along_axis(x, np.array(indices).reshape(24, 2, 1, 1), axis=2)
    return dict(matched_four=base.metrics(x[:4]), all=retrieval(x, rivals),
                exclude_seed=retrieval(x, rivals, True),
                selected=retrieval(choice, rivals, passing_pairs=passing_pairs),
                fixed_seed={str(seed): retrieval(x[:, :, i:i+1], rivals)
                            for i, seed in enumerate(d.SEEDS)})


def evaluate(root, model):
    from kao2koe.siglip import Encoder
    panels, images = base.unpack(root, d)
    rows = load_review(root)['records']
    chosen = select(rows)
    indices = [d.SEEDS.index(int(r['file'][-8:-4])) for r in chosen]
    encoder = Encoder(model, 'cpu')
    passing_pairs = [passes(a) and passes(b) for a, b in zip(chosen[::2], chosen[1::2])]
    features = {view: scores(x, indices, passing_pairs) for view,x in base.encode_views(encoder, images)}
    return dict(plan=d.fingerprint(d.plan()), checked_images=len(images),
                runtime={k: panels[0][k] for k in ('gpu', 'dtype', 'cpu_blocks', 'packages', 'python')},
                generation_seconds=round(sum(p['seconds'] for p in panels), 2),
                visual_review=report(rows), encoder=encoder.metadata, retrieval=features)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--model', type=Path, default=Path('models/siglip2-base-512'))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.folder, args.model), indent=2))
