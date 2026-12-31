"""Create a Colab CLI cell using only project prompts and pinned inference code."""
import argparse
from pathlib import Path
from ..m3_3_portraits.bundle import SUPERVISOR
from . import design as d

HERE = Path(__file__).parent
BASE = HERE.parent/'m3_3_portraits'
PANELS = [j['brief']+'-'+j['style'] for j in d.jobs()[::3]]


def cell(stage, start_panel=None):
    lines = [SUPERVISOR]
    if stage == 'setup' and start_panel is None:
        lines.append(f"Path('prepare.py').write_bytes({(BASE/'prepare.py').read_bytes()!r})")
        lines.append(f"run_stage('Setup', [sys.executable, '-u', 'prepare.py', {d.MODEL!r}, {d.REVISION!r}])")
    elif stage == 'render' and (start_panel is None or start_panel in PANELS):
        for path, name in ((HERE.parent/'m3_4_cast/design.py','cast34.py'),
                           (HERE.parent/'m3_5_prompts/design.py','prompts35.py'),
                           (HERE.parent/'m3_6_checkpoint/design.py','checkpoint36.py'),
                           (HERE.parent/'m3_7_anime/design.py','anime37.py'),
                           (HERE/'design.py','pilot.py'),
                           (HERE.parent/'m3_6_checkpoint/weights.json','weights.json'),
                           (BASE/'render.py','render.py')):
            lines.append(f"Path({name!r}).write_bytes({path.read_bytes()!r})")
        command = ("from pathlib import Path; import render; render.OUT = Path('/content/pilot38'); "
                   f"render.main(start_panel={start_panel!r})")
        lines.append(f"run_stage('Render', [sys.executable, '-u', '-c', {command!r}])")
    else:
        raise ValueError('Check stage and start panel')
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['setup','render'])
    parser.add_argument('--start-panel', choices=PANELS)
    args = parser.parse_args()
    print(cell(args.stage, args.start_panel))
