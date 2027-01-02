"""Secondary descriptions of setup deltas by pair and warm time by problem size."""
# usage: python3 -BS latency.py RECORDS

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from independent import require, summary, values
from projected import load


def inspect(root):
    ready = []
    by_size = defaultdict(list)
    for group in range(12):
        for case in range(6):
            name = f"{group:02}-{case:02}"
            base, candidate = [
                load(root / f"{name}-{arm}.json.gz") for arm in ("base", "candidate")
            ]
            require(values(base) == values(candidate), "not a common replay")
            a, b = summary(base), summary(candidate)
            size = base["header"]["problem"]["spec"]["steps"]
            require(size == (64 if case < 3 else 128), "problem")
            by_size[size].append((a[0] / 1e6, b[0] / 1e6, b[0] / a[0]))
            ready.append((b[2] - a[2]) / 1e6)
            if b[0] * 10 > a[0] * 11 or b[2] * 100 > a[2] * 115:
                print("inspect", name, size, a, b)
    for size, points in by_size.items():
        print(size, *map(median, zip(*points, strict=True)))
    print("ready change in ms", median(ready))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path)
    opts = cli.parse_args()
    for phase in ("a", "b"):
        print(phase)
        inspect(opts.records / ("slots-" + phase))
