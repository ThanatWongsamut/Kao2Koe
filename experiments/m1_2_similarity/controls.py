"""Create alternate synthetic readings of the M1.1 reference text."""
import argparse
import json
from pathlib import Path

from kao2koe.pilot import run, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("runs/m1.1"))
    parser.add_argument("--out", type=Path, default=Path("runs/controls"))
    parser.add_argument("--offline", action="store_true")
    choices = json.loads(Path(__file__).with_name("controls.json").read_text(encoding="utf-8"))
    parser.add_argument("--only", nargs="+", choices=list(choices), default=list(choices))
    args = parser.parse_args()
    source = json.loads((args.pilot / "reference.json").read_text(encoding="utf-8"))
    validate(source["config"])
    for name in args.only:
        config = {**source["config"], **choices[name]}
        run("design", config, args.out / name, "cpu", args.offline)


if __name__ == "__main__":
    main()
