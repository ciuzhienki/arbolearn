"""Compare the compressed scan with exhaustive conditional laws. Optionally export checks."""

import argparse
from collections import defaultdict
from fractions import Fraction as F
from itertools import chain, product
from math import log1p
from pathlib import Path
from statistics import median

from absorb import enumerate_assignments, flow, target
from scan import paired

MAX = 2**64 - 1


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def examples():
    for lo, k in product((2, 6), (2, 3, 4)):
        high = 8
        middle = (lo + high) // 2
        levels = lo, middle, high
        vectors = tuple(product(levels, repeat=2))
        for counts, m, x in product(((1, 1), (1, 3)), vectors, vectors):
            yield counts, k, lo, high, m, x
        for counts in ((1, 2, 3), (4, 2, 1)):
            bottom = (lo,) * 3
            top = (high,) * 3
            for m, x in (
                (bottom, top),
                (levels, levels[::-1]),
                (bottom, (lo, high, lo)),
                (top, (middle, high, high)),
                ((high, lo, middle), (lo, middle, middle)),
                ((lo + 1, lo, high - 1), (middle, high, lo + 1)),
                ((lo, high, lo + 1), (high - 1, lo, middle)),
                ((lo, middle, lo), (middle, high, lo)),
            ):
                yield counts, k, lo, high, m, x

    yield (1, 2, 1, 3), 3, 1, 6, (1, 2, 3, 1), (2, 4, 6, 2)
    yield (7, 0, 1, 1, 3), 2, 3, 9, (3, 9, 8, 5, 4), (4, 3, 8, 9, 7)
    yield (4, 2, 1, 3, 1), 2, 1, 4, (1, 2, 3, 1, 2), (4, 1, 3, 4, 1)
    yield (14, 1, 3), 4, 2, 2, (2,) * 3, (2,) * 3
    yield (MAX, MAX), 3, 1, 2, (1, 2), (2, 1)
    yield (MAX, 1, 1), 2, 1, MAX, (MAX, MAX, 1), (MAX, MAX - 1, MAX)
    yield (1, MAX), 4, 1, MAX, (1, MAX), (MAX, 1)
    # Adjacent products near 2^128 differ by just one.
    for m, x in (((MAX, MAX - 1), (MAX - 1, MAX - 2)), ((MAX, MAX), (MAX - 1, MAX))):
        for u, v in ((m, x), (x, m)):
            yield (3, 5), 2, MAX - 2, MAX, u, v
    yield (1,), 2, 1, MAX, (1,), (MAX,)


def pack(output, case, record, expected):
    counts, k, lo, hi, m, x = case
    ends, blocks = record
    initial = sorted(set(ends))
    slots = initial + list(chain.from_iterable(blocks))
    row = [k, len(slots), sum(counts), lo, hi, len(initial), *slots, *ends]
    end = len(initial)
    for block in blocks:
        end += len(block)
        row.append(end)
    for seq in (counts, m, x):
        row.extend(seq[i] for i in slots)
    row.extend(float(expected[i]) for i in slots)
    print(*row, file=output)


def l2(vector):
    return sum(v * v for v in vector)


def divergence(counts, m, x):
    """Stable diagnostic only. No floating point gate for the analytic theorem."""
    pi = tuple(
        F(i * j, sum(a * b for a, b in zip(counts, x, strict=True)))
        for i, j in zip(counts, x, strict=True)
    )
    result = 0.0
    for p, d in zip(pi, target(counts, m, x), strict=True):
        if not p:
            continue
        u = p + d
        r = float(-d / u)
        if abs(r) < 1e-3:
            scalar = sum((-r) ** i / (i * (i - 1)) for i in range(2, 9))
        else:
            scalar = (1 + r) * log1p(r) - r if r > -1 else 1.0
        result += float(u) * scalar
    return result


def check(case, output=None):
    counts, k, lo, hi, m, x = case
    expected = target(counts, m, x)
    records = {}
    second = 0
    assignments = 0
    for record, p, weighted in enumerate_assignments(*case):
        assignments += 1
        second += l2(flow(m, x, weighted, k)) / p
        mass, mixed = records.setdefault(record, (0, defaultdict(F)))
        for edge, value in weighted.items():
            mixed[edge] += value
        records[record] = (mass + p, mixed)
    require(sum(p for p, _ in records.values()) == 1, "total mass")
    after = 0
    acc = [F(0)] * len(m)
    for record, (prob, mixed) in records.items():
        ends, blocks = record
        paid = set(ends).union(*blocks)
        c, u, v = [{i: seq[i] for i in paid} for seq in (counts, m, x)]
        chance, pairs, gradient = paired(sum(counts), c, lo, hi, record, u, v)
        require(chance == prob and prob > 0, ("probability", record))
        require(len(pairs) == len(paid) * (len(paid) - 1), "incomplete pairs")
        require(
            all(prob * a == mixed[ij] and a >= 0 for ij, a in pairs.items()),
            ("edge", record),
        )
        ref = flow(m, x, mixed, k)
        require(paid == gradient.keys() and sum(gradient.values()) == 0, "zero sum")
        require(
            all(prob * gradient.get(i, 0) == a for i, a in enumerate(ref)), "coordinate"
        )
        if not any(expected):
            require(not any(gradient.values()), "agreement")
        for i, value in enumerate(ref):
            acc[i] += value
        after += prob * l2(gradient.values())
        if output is not None:
            pack(output, case, record, gradient)
    require(tuple(acc) == expected, "mean")
    before, saved = second - l2(expected), after - l2(expected)
    require(0 <= saved <= before, "terminal integration")
    cap = k * float(saved) / (4 * divergence(counts, m, x)) if saved else 0
    return assignments, len(records), saved / before if before else None, cap


def ablate():
    c = {0: 1, 1: 1}
    r = ((0, 1), ((), ()))
    args = 2, c, 1, 3, r, c
    for x, ratio in ((c, F(1, 2)), ({0: 3, 1: 1}, F(2, 3))):
        _, exact, full = paired(*args, x)
        _, wrong, bad = paired(*args, x, replace=True)
        require(
            sum(wrong.values()) == ratio * sum(exact.values()), "without replacement"
        )
        require(bad[0] == ratio * full[0], "wrong gradient")
    case = (1, 1), 2, 1, 3, (1, 1), (3, 1)
    check(case)
    require(full[0] == -F(3, 8) and bad[0] == -F(1, 4), "ablation")
    return case


def run(output):
    ablate()
    assignments = records = menus = 0
    ratios, caps = [], []
    for case in examples():
        try:
            total, count, ratio, cap = check(case, output)
        except Exception as error:
            raise ValueError(case) from error
        menus += 1
        assignments += total
        records += count
        if ratio is not None:
            ratios.append(ratio)
        caps.append(cap)
        if menus % 100 == 0:
            print("checked", menus, records, flush=True)
    print("menus", menus, "assignments", assignments, "records", records)
    print(
        "risk",
        len(ratios),
        "strict",
        sum(r < 1 for r in ratios),
        "median",
        float(median(ratios)),
        "largest",
        float(max(ratios)),
    )
    print("maximum KL fraction (rounded)", max(caps))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--packets", type=Path)
    args = cli.parse_args()
    if args.packets is None:
        run(None)
    else:
        with args.packets.open("x") as out:
            run(out)
