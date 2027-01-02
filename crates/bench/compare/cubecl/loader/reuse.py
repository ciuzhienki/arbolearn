"""Check both compiler panels and report warmed module creation times in ms."""

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "crates/device/bench"))
from _timing import p95

CASES = ("exchange", "q", "filter", "alternate")
PAIRS = (("13.5.79", "cubin"), ("13.0.88", "ptx"))


def read(path):
    with path.open(newline="") as handle:
        rows = csv.reader(handle)
        next(rows)
        for compiler, fmt in PAIRS:
            for case in CASES:
                for block in range(21):
                    for first in (True, False):
                        reuse = first == (block % 2 == 0)
                        hit = reuse and block != 0 and case != "alternate"
                        key = compiler, case, block, first, reuse, hit, fmt
                        *labels, ns = next(rows)
                        if labels != [str(x).lower() for x in key] or int(ns) <= 0:
                            raise ValueError(f"Invalid observation at {key}")
                        if block:
                            yield compiler, case, reuse, int(ns) / 1e6
        if next(rows, None) is not None:
            raise ValueError("Unexpected trailing data")


def report(path):
    groups = defaultdict(list)
    for compiler, case, reuse, ms in read(path):
        groups[compiler, case, reuse].append(ms)
    for (compiler, case, reuse), values in groups.items():
        print(
            compiler,
            case,
            "reuse" if reuse else "empty",
            f"{statistics.median(values):.4f}",
            f"{p95(values):.4f}",
        )


if __name__ == "__main__":
    report(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else ROOT / "docs/performance/burn/profiling/a16-loader/modules.csv"
    )
