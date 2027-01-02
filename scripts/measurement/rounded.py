"""Replay study-specific summation orders across the Python 3.12 change."""

import argparse
import math
import runpy
import subprocess
import sys
import tempfile
from functools import reduce
from importlib import import_module
from itertools import chain
from operator import add
from pathlib import Path

PERIODS = "training.quality.refresh.periods.review"
READERS = {
    "history": ("compute/history/review.py", "oracle"),
    "shrink": ("compute/history/shrink/review.py", "oracle"),
    "intervals": ("compute/history/shrink/intervals.py", "oracle"),
    "residual": ("compute/history/residual/review.py", "correction"),
    "residual-run": ("compute/history/residual/run.py", "correction"),
    "stream": ("compute/stream/checks/diagnostics.py", PERIODS),
    "support": ("compute/stream/support/review.py", PERIODS),
    "menu": ("compute/stream/menu/review.py", PERIODS),
    "paths": ("compute/risk/paths/run.py", "analysis"),
    "siblings": ("compute/width/siblings/review.py", "diagnose"),
}
SEQUENTIAL = {
    "boards": ("compute/parallel/boards/review.py", "metrics"),
    "student": ("compute/parallel/gradients/student/evaluate.py", "simulate"),
}


def column_sum(values):
    """Retain integer counts and compensate only the floating point columns."""
    items = iter(values)
    try:
        first = next(items)
    except StopIteration:
        return 0
    combine = math.fsum if isinstance(first, float) else sum
    return combine(chain((first,), items))


def sequential_sum(values, /, start=0):
    """Match the original left fold, including exact integer and Fraction inputs."""
    return reduce(add, values, start)


def gradients(root):
    """Use the registered review plan, redirect just the affected child process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("supply a positive CPU count")
    sys.path.insert(0, str(root / "compute/parallel/gradients"))
    review = import_module("recheck")
    original = review.run

    def run(script, *options):
        if script != "student/evaluate.py":
            return original(script, *options)
        print("Checking", script, flush=True)
        subprocess.run(
            [sys.executable, "-BS", __file__, "student", *options], check=True
        )

    review.run = run
    with tempfile.TemporaryDirectory() as work:
        review.review(args.records.resolve(strict=True), Path(work), args.jobs)


def main():
    names = [*READERS, *SEQUENTIAL, "gradients"]
    if len(sys.argv) < 2 or sys.argv[1] not in names:
        raise SystemExit(f"Choose one of {names} followed by the reader arguments")
    name = sys.argv.pop(1)
    root = Path("bench/compare").resolve()
    if name == "gradients":
        gradients(root)
        return
    source, module = (SEQUENTIAL if name in SEQUENTIAL else READERS)[name]
    reader = root / source
    sys.path.insert(0, str(reader.parent))
    if name in SEQUENTIAL:
        if name == "student":
            # Let the student's import path resolve the same simulation helpers.
            import_module("data")
        import_module(module).sum = sequential_sum
    elif sys.version_info < (3, 12):
        sys.path.insert(
            1, str(root / "compute/history" if module == "oracle" else root)
        )
        # Apply compensated summation only in this scoring module. Leave builtins untouched.
        mixed = module in {"analysis", "diagnose"}
        import_module(module).sum = column_sum if mixed else math.fsum
    runpy.run_path(str(reader), run_name="__main__")


if __name__ == "__main__":
    main()
