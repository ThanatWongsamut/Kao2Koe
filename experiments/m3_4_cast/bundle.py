"""Reuse the tested M3.3 BF16 pipeline in separate setup and rendering cells."""
import argparse
from pathlib import Path
from experiments.m3_3_portraits.bundle import SUPERVISOR
from .design import BRIEFS

HERE = Path(__file__).parent
BASE = HERE.parent/'m3_3_portraits'


def cell(stage, brief=None):
    if brief is not None and (stage != 'render' or brief not in BRIEFS):
        raise ValueError('Choose one of the planned briefs for rendering')
    lines = [SUPERVISOR]
    if stage == 'setup':
        lines.append(f"Path('prepare.py').write_bytes({(BASE/'prepare.py').read_bytes()!r})")
        lines.append("run_stage('Setup', [sys.executable, '-u', 'prepare.py'])")
    elif stage == 'render':
        for src, name in ((HERE/'design.py', 'pilot.py'), (BASE/'weights.json', 'weights.json'),
                          (BASE/'render.py', 'render.py')):
            lines.append(f"Path({name!r}).write_bytes({src.read_bytes()!r})")
        command = "from pathlib import Path; import render; render.OUT = Path('/content/pilot34'); "
        command += "render.main()" if brief is None else f"render.main(brief={brief!r})"
        lines.append(f"run_stage('Render', [sys.executable, '-u', '-c', {command!r}])")
    else:
        raise ValueError('expected setup or render')
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['setup', 'render'])
    parser.add_argument('--brief', choices=BRIEFS, help='Resume one character on a fresh VM')
    args = parser.parse_args()
    print(cell(args.stage, args.brief))
