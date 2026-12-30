"""Reuse the tested M3.3 BF16 pipeline in separate setup and rendering cells."""
import argparse
from pathlib import Path
from experiments.m3_3_portraits.bundle import SUPERVISOR

HERE = Path(__file__).parent
BASE = HERE.parent/'m3_3_portraits'


def cell(stage):
    lines = [SUPERVISOR]
    if stage == 'setup':
        lines.append(f"Path('prepare.py').write_bytes({(BASE/'prepare.py').read_bytes()!r})")
        lines.append("run_stage('Setup', [sys.executable, '-u', 'prepare.py'])")
    elif stage == 'render':
        for src, name in ((HERE/'design.py', 'pilot.py'), (BASE/'weights.json', 'weights.json'),
                          (BASE/'render.py', 'render.py')):
            lines.append(f"Path({name!r}).write_bytes({src.read_bytes()!r})")
        command = "from pathlib import Path; import render; render.OUT = Path('/content/pilot34'); render.main()"
        lines.append(f"run_stage('Render', [sys.executable, '-u', '-c', {command!r}])")
    else:
        raise ValueError('expected setup or render')
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['setup', 'render'])
    print(cell(parser.parse_args().stage))
