"""Use the same worker build and shared Othello search as the pool study."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "slice"))

import compile as worker

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--portable", action="store_true")
    args = parser.parse_args()
    worker.HERE = HERE
    worker.build(args.work.resolve(), args.check, args.portable)
