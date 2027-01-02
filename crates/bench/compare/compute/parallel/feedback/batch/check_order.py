"""Compare direct ordered flows to separated matrix actions on every compressed record."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from statistics import median

from absorb import enumerate_assignments, target
from ordered import kernel, separated, weights
from verify import examples, l2, pack, require


def transfer(q, mixed, k):
    result = [F(0)] * len(q)
    for (i, j), weight in mixed.items():
        step = weight * q[i][j] / (k * (k - 1))
        result[i] += step
        result[j] -= step
    return result


def check(case, packets):
    counts, k, lo, hi, m, x = case
    ratios = tuple(F(a, b) for a, b in zip(x, m, strict=True))
    w = [[(b - a) / (a + b) for b in ratios] for a in ratios]
    q = [[kernel(a, b) for b in ratios] for a in ratios]
    omit = [[kernel(a, b, correct=False) for b in ratios] for a in ratios]
    for i, j in product(range(len(x)), repeat=2):
        a, b = ratios[i], ratios[j]
        require(b * q[i][j] - a * q[j][i] == b - a, "balance")
        require(64 * abs(q[i][j] - w[i][j]) <= w[i][j] ** 2, "tolerance")
    records = {}
    for record, p, weighted in enumerate_assignments(*case):
        total, mixed = records.setdefault(record, (0, defaultdict(F)))
        for edge, value in weighted.items():
            mixed[edge] += value
        records[record] = (total + p, mixed)
    expected = target(counts, m, x)
    mean = [F(0)] * len(x)
    dropped = mean.copy()
    switched = mean.copy()
    old = new = 0
    for record, (p, mixed) in records.items():
        ends, blocks = record
        paid = set(ends).union(*blocks)
        direct = transfer(q, mixed, k)
        base = transfer(w, mixed, k)
        lost = transfer(omit, mixed, k)
        c, u, v, r = [{i: seq[i] for i in paid} for seq in (counts, m, x, ratios)]
        apply = weights(sum(counts), c, lo, hi, record, u, v)
        actual = separated(r, k, apply)
        require(sum(actual.values()) == 0, "mass")
        if len(set(r.values())) == 1:
            require(not any(actual.values()), "proportional")
        for i, value in enumerate(direct):
            require(p * actual.get(i, 0) == value, ("scan", record, i))
            mean[i] += value
            dropped[i] += lost[i]
            switched[i] += base[i] if len(paid) <= 2 else value
        old += l2(base) / p
        new += l2(direct) / p
        if packets is not None:
            pack(packets, case, record, actual)
    require(tuple(mean) == expected, "ordered gradient bias")
    base = old - l2(expected)
    ordered = new - l2(expected)
    require(base >= 0 and ordered >= 0, "variance")
    if not base:
        require(not ordered, "absent risk")
    bias = {}
    for name, values in (("drop", dropped), ("switch", switched)):
        if values != mean:
            bias[name] = [a - b for a, b in zip(values, mean, strict=True)]
    return len(records), ordered / base if base else None, bias


def run(packets):
    records = 0
    ratios, first = [], {}
    counts = Counter()
    for n, case in enumerate(examples(), 1):
        try:
            size, ratio, bias = check(case, packets)
        except Exception as error:
            raise ValueError(case) from error
        records += size
        if ratio is not None:
            ratios.append(ratio)
        for name, error in bias.items():
            first.setdefault(name, (case, error))
            counts[name] += 1
        if n % 100 == 0:
            print("checked", n, records, flush=True)
    print("records", records, "positive", len(ratios))
    print("better", sum(x < 1 for x in ratios), "worse", sum(x > 1 for x in ratios))
    print(
        "min median max", float(min(ratios)), float(median(ratios)), float(max(ratios))
    )
    for name, (case, error) in first.items():
        print(name, counts[name], case, error)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--packets", type=Path)
    args = cli.parse_args()
    if args.packets is None:
        run(None)
    else:
        with args.packets.open("x") as output:
            run(output)
