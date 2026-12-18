"""Run one preselected diagnostic sheet on four new copies of a stopped disposable fixture."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from .export_autobiography import stopped
from .pursuit import MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("sheet", type=int)
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    if out.is_relative_to(source) or source.is_relative_to(out) or not args.calibration.is_file():
        parser.error("Use disjoint paths and a frozen calibration")
    options = args.options
    blocked = (
        "--output",
        "--python",
        "--stage34",
        "--pursuit-",
        "--pilot-",
        "--authorize-",
        "--probe-",
        "--inspect",
        "--validate-",
        "--check-",
        "--indefinite",
    )
    if any(v.startswith(blocked) for v in options):
        parser.error("Supply only the finite, listener-free reference options")
    modes = MODES[1:]
    with stopped(source) as state:
        if "stage34" in state or not (source / "lineage.json").is_file():
            parser.error("Use a disposable Full social copy before pursuit activation")
        if any(p.is_symlink() for p in source.rglob("*")):
            parser.error("Linked files could compromise isolation")
        out.mkdir()
        for mode in modes:
            shutil.copytree(source, out / mode)
    for mode in modes:
        subprocess.run(
            [
                "node",
                "scripts/continual-lifetime.mjs",
                *options,
                "--python",
                sys.executable,
                "--output",
                out / mode,
                "--stage34",
                mode,
                "--pursuit-sheet",
                str(args.sheet),
                "--pursuit-calibration",
                args.calibration,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
