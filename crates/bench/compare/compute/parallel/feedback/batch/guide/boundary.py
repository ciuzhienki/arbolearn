"""Summarize all threshold cases without dropping inconvenient observations."""
# usage: python3 -BS boundary.py FILE [--other FILE]

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

SIZES = (15, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1024, 4096)
OPTIONS = ("ordinary", "ones", "peak", "sparse", "wide", "floor")


def samples(path):
    lines = iter(path.read_text().splitlines())
    cases = defaultdict(list)
    fingerprints = []
    for seed in range(41, 45):
        for n in SIZES:
            for k in (4, 2 * n - 1, 2 * n, 2 * n + 1, 4 * n, 16 * n):
                names = ("sharp",) if k == 4 else OPTIONS
                for name in names:
                    line = next(lines, "").split()
                    calls = (8192 + k - 1) // k
                    if len(line) != 9 or line[:5] != list(
                        map(str, (seed, name, n, k, calls))
                    ):
                        raise ValueError(line)
                    d, stamp, a, b = map(int, line[5:])
                    if (
                        not calls <= d <= calls * n
                        or not 0 <= stamp < 1 << 64
                        or min(a, b) < 1
                    ):
                        raise ValueError(line)
                    fingerprints.append((d, stamp))
                    div = 2 * calls * 1000
                    cases[name, n, k].append((a / div, b / div, b / a))
    if next(lines, None) is not None:
        raise ValueError("extra rows")
    return fingerprints, cases


def report(path, other=None):
    fingerprints, cases = samples(path)
    if other and fingerprints != samples(other)[0]:
        raise ValueError("changed tasks")
    flagged = []
    for (name, n, k), rows in cases.items():
        old, new, ratio = map(median, zip(*rows, strict=True))
        warn = ratio > 1.15 if old >= 10 else new - old > 1
        if warn:
            flagged.append((name, n, k))
        print(
            name,
            n,
            k,
            round(old, 4),
            round(new, 4),
            round(ratio, 5),
            sum(y > x for x, y, _ in rows),
            int(warn),
        )
    print("summary", len(fingerprints), len(cases), len(flagged))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--other", type=Path)
    args = cli.parse_args()
    report(args.path, args.other)
