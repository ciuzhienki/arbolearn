"""Two mark orientations with the same endpoint law. Exact subset differences."""
# usage: python3 -BS swap.py [--records PATH | --rare | --grid]

import argparse
import json
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
from statistics import median

from absorb import outcomes
from limits import bounds, decimal_bounds, rare
from one_check import check, grid, l2, normalized
from set_label import label


def subsets(p, s, m, x):
    """Work on one observed set. All inputs other than s are restricted to that set."""
    n = len(p)
    indices = range(n)
    probability = F(0)
    vector = [F(0)] * n
    for size in range(1, n + 1):
        for group in combinations(indices, size):
            mass = sum(p[i] for i in group)
            sign = (-1) ** (n - size)
            base = sign * s / (1 - (1 - s) * mass)
            probability += base * mass
            student = 1 - sum(p[i] * (1 - m[i]) for i in group)
            teacher = 1 - sum(p[i] * (1 - x[i]) for i in group)
            for i, j in combinations(group, 2):
                h = max(m[i], x[j]) + max(m[j], x[i])
                a, b = m[i] * x[j], m[j] * x[i]
                strength = h * (1 - mass) + mass * (a + b)
                edge = base * p[i] * p[j] * strength * (a - b)
                edge /= (a + b) * student * teacher
                vector[i] += edge
                vector[j] -= edge
    return probability, vector


def absorb(p, s, m, x):
    """Use no subset formula. Resolve the independent ticket processes both ways."""
    n = len(p)
    prob = defaultdict(F)
    for (order, _, _), mass in outcomes(p, s, m, x, marked=False).items():
        prob[tuple(sorted(order))] += mass
    single = defaultdict(lambda: [F(0)] * n)
    both = defaultdict(lambda: [F(0)] * n)
    for reverse in (False, True):
        first, second = (x, m) if reverse else (m, x)
        for (order, a, b), mass in outcomes(p, s, first, second, marked=True).items():
            if a == b:
                continue
            i, j = (b, a) if reverse else (a, b)
            pair, opposite = m[i] * x[j], m[j] * x[i]
            flow = mass * (pair - opposite) / (pair + opposite)
            key = tuple(sorted(order))
            if not reverse:
                single[key][i] += flow
                single[key][j] -= flow
            if first[a] == second[b]:
                flow /= 2
            if first[a] >= second[b]:
                both[key][i] += flow
                both[key][j] -= flow
    return prob, single, both


def score(case, *, compare=False, reverse=False):
    p, s, m, x = case
    n = len(p)
    check(sum(p) == 1 and min(p) > 0, "prior")
    check(0 < s < 1 and s <= min(*m, *x) <= max(*m, *x) <= 1, "scores")
    u, pi = normalized(p, m), normalized(p, x)
    gradient = tuple(a - b for a, b in zip(u, pi, strict=True))
    indices = range(n)
    if compare:
        prob, single, both = absorb(*case)
    sums = [F(0)] * n
    total = risk = original = known = F(0)
    for size in range(1, n + 1):
        for group in combinations(indices, size):
            paid = [tuple(row[i] for i in group) for row in (p, m, x)]
            mass, row = subsets(paid[0], s, paid[1], paid[2])
            check(mass > 0 and sum(row) == 0, "invalid mass")
            if reverse:
                swapped, inverse = subsets(paid[0], s, paid[2], paid[1])
                check(mass == swapped and row == [-r for r in inverse], "swap")
            values = [F(0)] * n
            for i, r in zip(group, row, strict=True):
                values[i] = r
                sums[i] += r
            total += mass
            measured = [r / mass for r in values]
            risk += mass * l2(measured, gradient)
            if compare:
                check(prob[group] == mass and both[group] == values, "mark process")
                original += mass * l2([v / mass for v in single[group]], gradient)
                previous, old = label(p, s, m, {i: x[i] for i in group})
                check(previous == mass, "known student mass")
                known += mass * l2(old, pi)
                if n == 2:
                    check(tuple(u[i] - measured[i] for i in indices) == old, "binary")
    check(total == 1 and tuple(sums) == gradient, "mean")
    if u == pi:
        check(risk == 0, "agreement")
    return risk, original, known


def certify(path):
    keys = [
        (n, b, k)
        for n in range(3, 7)
        for b in (False, True)
        for k in (1729, 2718, 3141)
    ]
    for line, key in zip(path.read_text().splitlines(), keys, strict=True):
        row = json.loads(line, parse_float=F)
        check((row["n"], row["local"], row["seed"]) == key, "schedule")
        p = [z / sum(row["p"]) for z in row["p"]]
        case = p, row["s"], row["m"], row["x"]
        risk, _, _ = score(case, reverse=True)
        low, high = bounds(case, risk)
        check(high - low < F(1, 10**12), "imprecise interval")
        status = "above" if low > 1 else "below" if high < 1 else "ambiguous"
        print(
            *key,
            row["generations"],
            float(row["best"]),
            status,
            *decimal_bounds((low, high), 15),
            flush=True,
        )


def adverse():
    for s in (F(1, 100), F(1, 3), F(1, 2), F(9, 10)):
        case = rare(s, F(1, 10**10), F(1, 10**7))
        risk, _, _ = score(case, compare=True, reverse=True)
        print("binary", s, *decimal_bounds(bounds(case, risk)))
    for s in (F(1, 1000), F(1, 10000)):
        for power in range(-3, 4):
            for top in (False, True):
                p, _, m, x = rare(s, s**4, s**2, s * F(2) ** power)
                if top:
                    m, x = (*m[:-1], F(1)), (*x[:-1], F(1))
                case = p, s, m, x
                risk, previous, _ = score(case, compare=True, reverse=True)
                interval = bounds(case, risk)
                if not power and not top:
                    check(interval[1] < F(1005, 1000), "split not repaired")
                print(
                    "split",
                    s,
                    power,
                    top,
                    *decimal_bounds(interval),
                    *decimal_bounds(bounds(case, previous)),
                )


def report():
    scores = []
    count = 0
    for i, case in enumerate(grid()):
        a, b, c = score(case, compare=True, reverse=i % 50 == 0)
        count += 1
        if b:
            scores.append((a / b, a / c))
        else:
            check(a == c == 0, "null comparison")
    print(count, len(scores))
    for row in zip(*scores, strict=True):
        print(
            sum(x < 1 for x in row),
            sum(x > 1 for x in row),
            float(min(row)),
            float(median(row)),
            float(max(row)),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--records", type=Path)
    mode.add_argument("--rare", action="store_true")
    mode.add_argument("--grid", action="store_true")
    args = cli.parse_args()
    if args.rare:
        adverse()
    elif args.grid:
        report()
    else:
        certify(args.records)
