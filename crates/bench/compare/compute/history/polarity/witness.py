# usage: python3 -BS witness.py
"""Exact checks for the complete-row advantage rule. No simulation or training."""

import argparse
from bisect import bisect_left
from collections import Counter
from contextlib import redirect_stdout
from fractions import Fraction as F
from io import StringIO
from itertools import accumulate, product
from math import ceil, lcm, sqrt
from pathlib import Path

ZERO = F(0)
HALF = F(1, 2)
R = (F(1, 8), HALF, F(1))
W = (F(1, 4), HALF, F(1, 4))
OMEGA = (ZERO, ZERO, F(1, 10))
BETA = (F(1, 10), -F(1, 4), F(3, 20))
MIRROR = (-F(1, 10), F(1, 10), ZERO)


def sign(t):
    return (t > 0) - (t < 0)


def project(v):
    a, b, c = v
    h = (a + b - c) / 3
    return a - h, b - h, c + h


def labels(z, beta):
    rows = []
    for index, direction in enumerate((z, z, -z)):
        row = {}
        for r, w, b, shift in zip(R, W, beta, OMEGA, strict=True):
            signed = direction * b + (shift if index else 0)
            row[r], row[-r] = (w + signed) / 2, (w - signed) / 2
        assert min(row.values()) >= 0 and sum(row.values()) == 1
        rows.append(row)
    return rows


def adjust(e, d, method):
    overlap = min(abs(e), abs(d))
    old = sign(e) * overlap * HALF
    fresh = sign(d) * overlap * HALF
    full = d + min(max(e, min(0, d)), max(0, d))
    assert d + old + fresh == full
    return {"raw": d, "unsigned": d + old, "scale": d + fresh, "full": full}[method]


def expected(row, e, method):
    return sum(p * adjust(e, d, method) for d, p in row.items())


def update(rows, e, method):
    return project(expected(row, a, method) for row, a in zip(rows, e, strict=True))


def boundary(rows, t):
    return tuple(
        expected(row, e, "full") for row, e in zip(rows, (0, t, t), strict=True)
    )


def fixed_point(rows, case):
    # At a root of the projected equations, the three residuals are (-l, -l, l).
    slopes, offsets = [], []
    for row, x in zip(rows, case, strict=True):
        h = sum(p for d, p in row.items() if sign(d) == sign(x) and abs(d) > abs(x))
        slopes.append(1 - h)
        offsets.append(expected(row, x, "full") - x * h)
    a, b, c = (1 / slope for slope in slopes)
    u, v, w = offsets
    l = (a * u + b * v - c * w) / (a + b + c)
    result = (a * (u - l), b * (v - l), c * (w + l))
    assert update(rows, result, "full") == result
    return result


def statistic(rows, t, method):
    # Integer masses from three independent state rows. Keep rational score coordinates.
    out = Counter()
    for ds in product(*rows):
        prob = rows[0][ds[0]] * rows[1][ds[1]] * rows[2][ds[2]]
        a, b, c = (adjust(e, d, method) for e, d in zip((0, t, t), ds, strict=True))
        out[2 * a - b + c] += prob
    assert out.total() == 1
    return out


def hit_rates(dist, budgets=(1, 4, 16)):
    # At even budgets, combine two independent half sums by counting signs.
    grid = lcm(*(x.denominator for x in dist))
    mass = lcm(*(p.denominator for p in dist.values()))
    step = {int(x * grid): int(p * mass) for x, p in dist.items() if p}
    cur = {0: 1}
    rates = {}
    for n in range(1, max((k + 1) // 2 for k in budgets) + 1):
        nxt = {}
        for x, a in cur.items():
            for y, b in step.items():
                nxt[x + y] = nxt.get(x + y, 0) + a * b
        keys = sorted(nxt)
        prefix = list(accumulate((nxt[x] for x in keys), initial=0))
        assert prefix[-1] == mass**n
        for k, other in ((2 * n - 1, cur), (2 * n, nxt)):
            if k in budgets:
                twice = sum(
                    count * (2 * prefix[bisect_left(keys, -x)] + nxt.get(-x, 0))
                    for x, count in other.items()
                )
                rates[k] = 1 - F(twice, 2 * mass**k)
        cur = nxt
    return [float(rates[k]) for k in budgets]


def ternary_boundary(p, q):
    mu = p - q
    positive = p * (1 - q)
    nonzero = positive + (1 - p) * q
    return mu, 1 - positive, 1 - nonzero / 2


def ternary_checks():
    for two, three in (
        ((F(1, 5), ZERO), (F(3, 5), HALF)),
        ((F(3, 5), F(2, 5)), (F(1, 10), ZERO)),
    ):
        a = ternary_boundary(*two)
        b = ternary_boundary(*three)
        full = (b[1] * a[0] - a[1] * b[0]) / (a[1] + b[1])
        unsigned = (b[2] * a[0] - a[2] * b[0]) / (a[2] + b[2])
        assert (a[0] - b[0]) / 2 == F(1, 20)
        print("ordinary, unsigned, full thresholds", F(1, 20), unsigned, full)
    assert expected({F(1): F(3, 5), F(-1): F(2, 5)}, -1, "full") == -F(1, 5)


def row_checks():
    for count in (1, 2, 3):
        for predictions in product((-2, 0, 3), repeat=count):
            for labels in product((-1, 0, 1), repeat=count):
                out = [
                    y - min(max(predictions) - q, max(labels) - y)
                    for q, y in zip(predictions, labels, strict=True)
                ]
                assert max(out) == max(labels)
                assert [y == max(labels) for y in labels] == [
                    x == max(out) for x in out
                ]
                if count == 2:
                    e = predictions[0] - predictions[1]
                    d = labels[0] - labels[1]
                    assert out[0] - out[1] == adjust(e, d, "full")


def main():
    row_checks()
    ternary_checks()
    for beta in (BETA, MIRROR):
        for z in (-1, 1):
            rows = labels(z, beta)
            first = update(rows, (0, 0, 0), "full")
            second = update(rows, first, "full")
            third = update(rows, second, "full")
            assert first == (0, F(1, 10), F(1, 10))
            assert second == (0, F(31, 200), F(31, 200))
            assert third[0] == z * sign(beta[0]) * F(1, 1000)
            root = fixed_point(rows, third)
            t = F(37, 184)
            a, b, c = boundary(rows, t)
            assert b + c == 2 * t and 2 * a - b + c == z * sign(beta[0]) * F(7, 920)
            for method in ("raw", "unsigned", "scale"):
                e = (0, 0, 0)
                for _ in range(8):
                    e = update(rows, e, method)
                    assert e[0] == 0
            print(
                "mirror" if beta == MIRROR else "primary",
                z,
                "fixed gaps",
                *(f"{float(x):+.8f}" for x in root),
            )
    for name, beta in (("primary", BETA), ("mirror", MIRROR)):
        rows = labels(1, beta)
        for method in ("raw", "full", "empirical"):
            dist = (
                rows[0]
                if method == "empirical"
                else statistic(rows, F(37, 184), method)
            )
            mean = sum(x * p for x, p in dist.items())
            var = sum(p * (x - mean) ** 2 for x, p in dist.items())
            print(
                name,
                method,
                "mean",
                mean,
                "sd",
                f"{sqrt(var):.7f}",
                "one SE",
                ceil(var / mean**2) if mean else "NA",
            )
            print(
                "probability positive with half ties at 1,4,16",
                *(f"{x:.8f}" for x in hit_rates(dist)),
            )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    if not __debug__:
        raise SystemExit("Run without -O to enable arithmetic checks.")
    report = StringIO()
    with redirect_stdout(report):
        main()
    if report.getvalue() != Path(__file__).with_name("checks.txt").read_text("utf-8"):
        raise SystemExit("checks.txt differs from the recomputed values")
    print(report.getvalue(), end="")
