"""Read the timing columns after the original checker has verified every decision."""
# usage: python3 -BS fresh.py PANELS.tsv.gz

import argparse
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist, fmean, median

ORDERS = ((0, 32, 38, 36), (32, 36, 0, 38), (36, 38, 32, 0), (38, 0, 36, 32))


def clocks(path):
    groups = defaultdict(list)
    with gzip.open(path, "rt", encoding="ascii") as stream:
        lines = csv.reader(stream, delimiter="\t")
        for fields in lines:
            tag, panel, index, _, _, _ = fields
            samples = groups[panel]
            if tag != "P" or int(index) != len(samples):
                raise ValueError("clock panel order")
            for _ in range(8):
                next(lines)
            values = {}
            for arm in ORDERS[len(samples) % 4]:
                tag, code, ns, *_ = next(lines)
                if tag != "D" or int(code) != arm or int(ns) <= 0:
                    raise ValueError("clock observation")
                values[arm] = int(ns)
            samples.append(values)
    if len(groups) != 2 or any(len(g) != 8192 for g in groups.values()):
        raise ValueError("incomplete clock series")
    return list(groups.values())


def lower(groups, lag):
    # Panel-centered Bartlett variance via squared moving sums with zero padding.
    total = sum(map(len, groups))
    mean = fmean(x for panel in groups for x in panel)
    var = 0.0
    for panel in groups:
        size = len(panel)
        center = fmean(panel)
        pad = [0.0] * lag
        points = pad + [x - center for x in panel] + pad
        sums = [math.fsum(points[i : i + lag + 1]) for i in range(size + lag)]
        var += math.fsum(x * x for x in sums) * size / ((size - 1) * (lag + 1))
    if var <= 0:
        return -math.inf
    return mean - NormalDist().inv_cdf(1 - 0.05 / 6) * math.sqrt(var) / total


def summarize(groups):
    for arm in ORDERS[0]:
        data = [p[arm] / 1000 for group in groups for p in group]
        print(arm or "protected", "mean and median us", fmean(data), median(data))
    for arm, sign in ((36, 1), (38, -1)):
        blocks = []
        for panel in groups:
            diffs = [sign * (p[0] - p[arm]) for p in panel]
            blocks.append(
                [sum(diffs[i : i + 16]) / 16000 for i in range(0, len(diffs), 16)]
            )
        print(arm, "oriented mean us by panel", *map(fmean, blocks))
        print(arm, "lower at lags 0, 4, 16", *(lower(blocks, k) for k in (0, 4, 16)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", type=Path)
    summarize(clocks(parser.parse_args().panels))
