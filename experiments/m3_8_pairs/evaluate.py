"""Score the locked visual choices against the complete opposite-style galleries."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

from ..m3_3_portraits.evaluate import encode_views, normalize, require
from ..m3_4_cast import selection
from ..m3_4_cast.evaluate import scores
from . import design as d, review


def mutual(x, indices):
    """Both directions must beat all 23 other roles. Reject ties."""
    unit = normalize(np.asarray(x,dtype=float))
    pick = np.take_along_axis(unit,np.array(indices).reshape(len(unit),2,1,1),axis=2)[:,:,0]
    sims = pick[:,0] @ pick[:,1].T
    hit = sims.diagonal().copy()
    np.fill_diagonal(sims,-np.inf)
    return ((hit>sims.max(axis=1)) & (hit>sims.max(axis=0))).tolist()


def decide(rows, pairs, matches):
    review.validate_pairs(rows,pairs)
    chosen = selection.select(rows)
    result = {}
    for i,key in enumerate(d.cast.BRIEFS):
        visual = all(map(selection.passes,chosen[i*2:i*2+2]))
        coherent = pairs[key]['coherent']
        whole, center = matches['whole'][i],matches['center'][i]
        if not visual:
            reason = 'portrait'
        elif not coherent:
            reason = 'consistency'
        elif not whole:
            reason = 'retrieval'
        else:
            reason = 'shortlist'
        result[key] = dict(**pairs[key],visual=visual,whole=whole,center=center,decision=reason)
    return result


def aggregate(decisions):
    buckets = Counter(v['decision'] for v in decisions.values())
    return dict(by_decision={k:buckets[k] for k in ('shortlist','portrait','consistency','retrieval')},
                visually_coherent=sum(v['coherent'] for v in decisions.values()),
                shortlist_also_matching_center=sum(v['decision']=='shortlist' and v['center']
                                                    for v in decisions.values()))


def evaluate(root, model):
    from kao2koe.siglip import Encoder
    images, hashes, runtime = review.load(root)
    rows = review.ratings(root,hashes)
    chosen = selection.select(rows)
    pairs = json.loads((root/'m3.8/pairs.json').read_text())
    review.validate_pairs(rows,pairs)
    indices = [d.SEEDS.index(int(r['file'][-8:-4])) for r in chosen]
    passing = [selection.passes(a) and selection.passes(b) for a,b in zip(chosen[::2],chosen[1::2])]
    encoder = Encoder(model,'cpu')
    retrieval, matches = {}, {}
    for view,x in encode_views(encoder,images):
        retrieval[view] = scores(x,indices,passing)
        # The shared evaluator also computes per-brief results for its four-role subset.
        del retrieval[view]['matched_four']['by_brief']
        matches[view] = mutual(x,indices)
        require(sum(matches[view])==retrieval[view]['selected']['both_directions'],'retrieval mismatch')
    decisions = decide(rows,pairs,matches)
    (root/'m3.8/decisions.json').write_text(json.dumps(decisions,indent=2))
    return dict(plan=d.fingerprint(d.plan()),sources=dict(Counter(j['source'] for j in d.candidates())),
                **runtime,checked_images=len(images),visual_review=selection.report(rows),
                encoder=encoder.metadata,retrieval=retrieval,readiness=aggregate(decisions))


if __name__=='__main__':
    print(json.dumps(evaluate(*map(Path,sys.argv[1:])),indent=2))
