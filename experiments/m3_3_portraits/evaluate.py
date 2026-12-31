"""Verify the complete pilot and compare SigLIP 2 retrieval across styles."""
import hashlib
import io
import json
from itertools import permutations
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from . import pilot as p


def require(ok, label):
    if not ok:
        raise ValueError(label)


def unpack(folder, design=p):
    seen, panels, pictures = set(), [], []
    source = getattr(design, 'WEIGHT_SOURCE', design)
    module = source.__file__ if getattr(source, 'OWN_WEIGHTS', False) else __file__
    weights = hashlib.sha256(Path(module).with_name('weights.json').read_bytes()).hexdigest()
    groups = {}
    for job in design.jobs():
        code = job['brief']+'-'+job['style']
        groups.setdefault(code, []).append(job['file'])
    for code, expected in groups.items():
        with zipfile.ZipFile(folder/(code+'.zip')) as z:
            require(sorted(z.namelist()) == sorted(expected+['manifest.json']), 'incorrect members')
            require(all(f.file_size < 6_000_000 for f in z.infolist()), 'unexpected file size')
            panel = json.loads(z.read('manifest.json'))
            require(panel['plan'] == design.fingerprint(design.plan()) and panel['weights'] == weights,
                    'plan or weight list changed')
            require([r['file'] for r in panel['images']] == expected, 'incorrect panel order')
            for row in panel['images']:
                blob = z.read(row['file'])
                require(hashlib.sha256(blob).hexdigest() == row['sha256'], 'changed file')
                img = Image.open(io.BytesIO(blob))
                require(img.format == 'PNG' and img.size == (design.WIDTH, design.HEIGHT)
                        and img.mode == 'RGB', 'format mismatch')
                pixels = np.asarray(img)
                checksum = hashlib.sha256(pixels.tobytes()).hexdigest()
                require(checksum not in seen and pixels.std(axis=(0, 1)).max() > 1, 'duplicate or flat image')
                seen.add(checksum)
                pictures.append(img)
        panels.append(panel)
    require(len(seen) == len(design.jobs()), 'incomplete run')
    for field in ('packages', 'gpu', 'dtype', 'cpu_blocks', 'python'):
        require(all(r[field] == panels[0][field] for r in panels), 'mixed runtime')
    return panels, pictures


def normalize(x):
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    require(np.all(np.isfinite(norms) & (norms > 0)), 'invalid features')
    return x / norms


def metrics(x):
    """Each query ranks four opposite-style mean embeddings. Also exclude its seed."""
    x = normalize(np.asarray(x, dtype=float))
    require(x.ndim == 4 and x.shape[:3] == (4, 2, 3), 'expected four paired trios')
    scores = np.einsum('bsid,csd->bsic', x, normalize(x[:, ::-1].mean(axis=2)))
    other = x[:, ::-1]
    loo = np.einsum('bsid,csid->bsic', x, normalize(other.sum(axis=2, keepdims=True) - other))
    truth = np.arange(4)[:, None, None]

    def hits(s):
        matched = np.take_along_axis(s, truth[..., None], axis=-1)
        rival = np.where(np.eye(4, dtype=bool)[:, None, None, :], -np.inf, s)
        return matched[..., 0] > rival.max(axis=-1)

    pairs = np.einsum('bid,cjd->bcij', x[:, 0], x[:, 1])
    affinity = pairs.mean(axis=(2, 3))
    within = np.einsum('bsid,bsjd->bsij', x, x)
    upper = np.triu_indices(3, 1)
    diagonal = np.eye(4, dtype=bool)
    perms = list(permutations(range(4)))
    means = np.array([np.mean(affinity[np.arange(4), perm]) for perm in perms])
    return dict(top1=int(hits(scores).sum()), exclude_seed=int(hits(loo).sum()),
                queries=24, by_brief=hits(scores).sum(axis=(1, 2)).tolist(),
                by_query_style=hits(scores).sum(axis=(0, 2)).tolist(),
                same_brief=round(float(affinity[diagonal].mean()), 5),
                different_brief=round(float(affinity[~diagonal].mean()), 5),
                same_style_across_seeds=np.round(within[:, :, upper[0], upper[1]].mean(axis=(0, 2)), 5).tolist(),
                assignments_at_least_observed=int((means >= means[0]-1e-10).sum()),
                assignments=len(perms))


def encode_views(encoder, images):
    """M3.3 and M3.4 use the same frame, style order and three seeds."""
    for view in ['whole', 'center']:
        views = []
        for img in images:
            if view == 'center':
                w, h = img.size
                img = img.crop((w//4, h//5, 3*w//4, h//5+w//2))
            else:
                square = Image.new('RGB', (p.HEIGHT, p.HEIGHT), (128, 128, 128))
                square.paste(img, ((p.HEIGHT-p.WIDTH)//2, 0))
                img = square
            views.append(img.resize((512, 512), Image.Resampling.BICUBIC))
        features = np.concatenate([encoder(views[i:i+4]) for i in range(0, len(images), 4)])
        yield view, features.reshape(-1, 2, 3, features.shape[-1])


def evaluate(folder, model_dir):
    from kao2koe.siglip import Encoder
    panels, images = unpack(folder)
    encoder = Encoder(model_dir, 'cpu')
    results = {view: metrics(x) for view, x in encode_views(encoder, images)}
    return dict(plan=p.fingerprint(p.plan()), checked_images=len(images),
                runtime={k: panels[0][k] for k in ('gpu', 'dtype', 'cpu_blocks', 'packages', 'python')},
                panel_seconds=[r['seconds'] for r in panels],
                encoder=encoder.metadata, retrieval=results)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--model', type=Path, default=Path('models/siglip2-base-512'))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.folder, args.model), indent=2))
