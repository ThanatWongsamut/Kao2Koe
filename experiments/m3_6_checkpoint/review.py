"""Use the M3.5 inspection sheets and rubric with a fresh permutation."""
from collections import defaultdict
from pathlib import Path
import sys

from ..m3_3_portraits.evaluate import unpack
from ..m3_5_prompts import review as prior
from . import design as d


def layout():
    groups = defaultdict(list)
    for j in d.jobs():
        groups[f"{j['key']}-{j['style']}"].append(j['file'])
    corners = prior.ordered([f for files in groups.values() for f in files], 'patch36')
    views = {key: prior.ordered(files, 'view36') for key, files in sorted(groups.items())}
    return corners, views


def load(root):
    panels, pics = unpack(root, d)
    return dict(zip((j['file'] for j in d.jobs()), pics, strict=True)), panels


def prepare(root):
    images, _ = load(root)
    prior.write_sheets(images, root/'blind', d.fingerprint(d.plan()), *layout())


def decode(form):
    return prior.decode_sheets(form, d.fingerprint(d.plan()), *layout())


if __name__ == '__main__':
    prepare(Path(sys.argv[1]))
