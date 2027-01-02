"""Build a separate worker with the same task extraction and compiler flags as controls."""

import argparse
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--libs", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location(
        "worker", HERE.parent / "controls/build.py"
    )
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.HERE = HERE
    worker.build(args.work.resolve(), args.libs, args.check)
