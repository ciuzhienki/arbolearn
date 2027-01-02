"""Exact support obstruction, compression costs, and sample moments."""
# usage: python3 -BS support.py

from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import prod

from joint import check
from sparse import l2, sign


def obstruction(k, floor, n, eps):
    """Divide both sides for b=floor(K/2) by the squared contrast."""
    both = 1 - 2 * (floor / (1 + floor)) ** k
    lower = 1 / ((k // 2) * both) - F(1, n)
    upper = (F(1, 2) + eps**2 / (12 * (1 - eps**2))) * 4 / k
    check(0 < eps <= (1 - floor) / (1 + floor), "infeasible teacher")
    check(lower > upper, (lower, upper))
    return lower, upper


def phi(values, b, enumerate_offsets=False):
    """Combine heavy and light terms, optionally checking the offset integral."""
    weights = sorted((abs(y) for y in values if y), reverse=True)
    if len(weights) <= b:
        return l2(weights)
    for j in range(b):
        light = sum(weights[j:])
        if light >= (b - j) * weights[j]:
            value = l2(weights[:j]) + light**2 / (b - j)
            if enumerate_offsets:
                check(sign(weights, b)[0] == value, "offset integration")
            return value
    raise ArithmeticError(weights)


def check_cost(values, counts, *, offsets=False):
    k = sum(counts)
    b = k // 2 + 1
    total = sum(t * copies for t, copies in zip(values, counts, strict=True))
    check(total == 0, "uncentered")
    merged = tuple(t * copies for t, copies in zip(values, counts, strict=True))
    raw = sum(t * z for t, z in zip(values, merged, strict=True))
    events = sum(n * (n - 1) for n in counts)
    bound = F(k - 2, k) - F(events, k * (k - 1))
    extra = phi(merged, b, offsets) - l2(merged)
    check(0 <= extra <= bound * raw, (values, counts, extra, bound * raw))
    return raw, events * raw, extra


def moments(k, counts, values):
    """Count all ordered samples and evaluate their average pair contrasts."""
    p = [F(n, sum(counts)) for n in counts]
    m = sum(t * q for t, q in zip(values, p, strict=True))
    d = [t - m for t in values]
    mu = [-t * q for t, q in zip(d, p, strict=True)]
    a, c = l2(p), l2(mu)
    var = sum(q * t**2 for q, t in zip(p, d, strict=True))
    expect = [0] * len(p)
    raw = cross = direct = cost = 0
    for draw in product(range(len(p)), repeat=k):
        mass = prod(p[i] for i in draw)
        hist = Counter(draw)
        y = [F(0)] * len(p)
        for i, j in combinations(draw, 2):
            delta = F(values[j] - values[i], k * (k - 1))
            y[i] += delta
            y[j] -= delta
        for i in hist:
            expect[i] += mass * y[i]
        t, tc, extra = check_cost([y[i] / hist[i] for i in hist], hist.values())
        raw += mass * t
        cross += mass * tc
        direct += mass * l2(y)
        cost += mass * extra
    check(expect == mu, "bias")
    check(raw == var / (k - 1), "sample variance")
    check(
        cross == (k - 2) * ((k - 1) * a * var + 2 * c) / (k - 1),
        "collision count",
    )
    separate = (k - 2) * (k - 3) * a * raw
    if k > 2 and var:
        check(cross > separate, "missing overlaps")
    target = 2 * (var - c) + (k - 2) * ((1 + a) * var - 3 * c)
    check(direct - c == target / (k * (k - 1)), "pair variance")
    check(direct - c + cost <= 2 * var / k, "budget bound")
    return len(p) ** k


def partitions(n, hi):
    if not n:
        yield ()
    for j in range(min(n, hi), 0, -1):
        for tail in partitions(n - j, j):
            yield (j, *tail)


def multiplicities(k):
    cases = 0
    for ns in partitions(k, k):
        width = len(ns)
        patterns = [
            [j < width // 2 for j in range(width)],
            [j == width - 1 for j in range(width)],
            [(j + 1) * (-1) ** j for j in range(width)],
        ]
        for pattern in patterns:
            mean = F(sum(n * f for n, f in zip(ns, pattern, strict=True)), k)
            check_cost([f - mean for f in pattern], ns, offsets=k <= 10)
            cases += 1
    return cases


if __name__ == "__main__":
    print("finite example", *obstruction(4, F(1, 2), 128, F(1, 8)))
    for k in range(2, 33):
        for floor in (F(1, 64), F(1, 2), F(127, 128)):
            delta = floor / (1 + floor)
            obstruction(k, floor, 8 * k * delta.denominator**k, delta**k / 128)
    print("other finite witnesses", 31 * 3)
    ordered = 0
    for k in range(2, 8):
        for counts, values in (
            ((1, 1, 1), (0, 1, 3)),
            ((9, 1, 3), (-7, 3, 3)),
            ((1, 40000, 9), (-17, 1, 1)),
            ((1, 8, 10000), (6, 31, 0)),
        ):
            ordered += moments(k, counts, values)
    print("ordered samples", ordered)
    print("centered samples", sum(multiplicities(k) for k in range(2, 33)))
