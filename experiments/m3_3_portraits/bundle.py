"""Print a Colab cell containing just the pinned, original pilot inputs and runner."""
from pathlib import Path


# A subprocess inheriting a notebook's file descriptors can hide the output
# from the CLI. Forward it explicitly and heartbeat during long downloads.
SUPERVISOR = """
import sys, subprocess, threading
from pathlib import Path

def run_stage(name, args):
    print('Starting', name, flush=True)
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors='replace') as process:
        def forward():
            for line in process.stdout:
                print(line, end='', flush=True)
        reader = threading.Thread(target=forward, daemon=True)
        reader.start()
        while True:
            try:
                status = process.wait(timeout=60)
                break
            except subprocess.TimeoutExpired:
                print(name, 'in progress', flush=True)
        reader.join()
        if status:
            raise RuntimeError(f'{name} exited with status {status}')
"""


def cell(setup=True):
    base = Path(__file__).parent
    lines = [SUPERVISOR]
    for f in ('pilot.py', 'weights.json', 'render.py', *(['prepare.py'] if setup else [])):
        lines.append(f"Path({f!r}).write_bytes({(base/f).read_bytes()!r})")
    if setup:
        lines.append("run_stage('Setup', [sys.executable, '-u', 'prepare.py'])")
    lines.append("run_stage('Render', [sys.executable, '-u', 'render.py'])")
    return '\n'.join(lines)


if __name__ == '__main__':
    print(cell())
