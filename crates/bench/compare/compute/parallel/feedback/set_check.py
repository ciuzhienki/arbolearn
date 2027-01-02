"""Verify the unordered-set estimator by direct absorption of all possible repeats."""

from collections import defaultdict
from fractions import Fraction as F
from statistics import median

import one
import set_label
from one_check import check, distribution, grid, l2, normalized, ratio


def verify(p, s, m, x):
    u, q = one.prepare(p, s, m)
    pi = normalized(p, x)
    orders = defaultdict(F)
    masses = defaultdict(F)
    label_sum = defaultdict(lambda: [F(0)] * len(p))
    for (order, i, j), weight in distribution(p, s, m, x).items():
        key = frozenset(order)
        masses[key] += weight
        orders[order] += weight
        if i is not None:
            a, b = x[i] * m[j], x[j] * m[i]
            flow = weight * (a - b) / (q * (a + b))
            label_sum[key][i] += flow
            label_sum[key][j] -= flow
    check(len(masses) == (1 << len(p)) - 1, "missing subset")
    mean = [0] * len(p)
    risk = F(0)
    for key, weight in masses.items():
        observed = {i: x[i] for i in key}
        prob, values = set_label.label(p, s, m, observed)
        check(prob == weight and sum(values) == 1, "probability or mass")
        for i, value in enumerate(values):
            check((value - u[i]) * prob == label_sum[key][i], "conditional output")
            mean[i] += value * prob
        if len(p) == 2:
            check(values == one.binary(p, s, m, observed), "binary optimum")
        risk += weight * l2(values, pi)
    prior = sum(
        weight * l2(one.label(p, s, m, {i: x[i] for i in order}, order), pi)
        for order, weight in orders.items()
    )
    check(tuple(mean) == pi and risk <= prior, "unbiasedness or contraction")
    return risk / prior if prior else None, ratio(risk, pi, tuple(u)) * float(
        (1 - s**2) / 4
    )


def main():
    reports = [verify(*case) for case in grid()]
    ratios = [r for r, _ in reports if r is not None]
    print(
        len(reports),
        "nonzero",
        len(ratios),
        "strict",
        sum(value < 1 for value in ratios),
        "median",
        float(median(ratios)),
        "range",
        float(min(ratios)),
        float(max(ratios)),
        "relative to lower bound",
        max(t for _, t in reports),
    )
    eps = F(1, 10**9)
    for s in (F(1, 20), F(1, 2), F(9, 10), F(999, 1000)):
        m = F(1), s / (1 - eps)
        change, constant = verify((eps, 1 - eps), s, m, (1 - eps, m[1]))
        print("rare", s, float(change), constant)


if __name__ == "__main__":
    main()
