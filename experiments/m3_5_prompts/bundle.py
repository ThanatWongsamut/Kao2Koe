"""Emit one CLI cell. Only the published controls and pinned renderer go to Colab."""
import argparse
from pathlib import Path
from ..m3_3_portraits.bundle import SUPERVISOR
from ..m3_4_cast.bundle import cell as previous
from . import design as d

HERE = Path(__file__).parent
BASE = HERE.parent / 'm3_3_portraits'
BRIEFS = list(dict.fromkeys(j['brief'] for j in d.jobs()))


def cell(stage, brief=None):
    if stage == 'setup' and brief is None:
        return previous('setup')
    if stage != 'render' or (brief is not None and brief not in BRIEFS):
        raise ValueError('Invalid stage or resume key')
    lines = [SUPERVISOR]
    for src, name in ((HERE.parent/'m3_4_cast/design.py', 'cast34.py'), (HERE/'design.py', 'pilot.py'),
                      (BASE/'weights.json', 'weights.json'), (BASE/'render.py', 'render.py')):
        lines.append(f"Path({name!r}).write_bytes({src.read_bytes()!r})")
    command = ("from pathlib import Path; import render; render.OUT = Path('/content/pilot35'); "
               f"render.main(brief={brief!r})")
    lines.append(f"run_stage('Render', [sys.executable, '-u', '-c', {command!r}])")
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['setup', 'render'])
    parser.add_argument('--brief', choices=BRIEFS)
    args = parser.parse_args()
    print(cell(args.stage, args.brief))
