"""Certify finite examples near the optimal constants at several fixed floors."""

import sys
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import together
from oracle import check
from set_limits import log_range


def designs(k):
    pairs = list(combinations(range(k), 2))
    yield {edge: F(1, len(pairs)) for edge in pairs}
    if k > 2:
        yield {(0, j): F(1, k - 1) for j in range(1, k)}
        plan = {edge: F(1, k) for edge in combinations(range(3), 2)} if k % 2 else {}
        plan.update({(j, j + 1): F(2, k) for j in range(3 if k % 2 else 0, k, 2)})
        yield plan


def graph(k, z, b, t, edges):
    degrees = [
        sum(weight for edge, weight in edges.items() if i in edge) for i in range(k)
    ]
    cap = sum(value**2 for value in degrees)
    second, mean = 0, 0
    for seen in product((0, 1), repeat=k):
        n = sum(seen)
        mass = z**n * (1 - z) ** (k - n)
        crossing = 0
        for (i, j), weight in edges.items():
            for u, v in ((i, j), (j, i)):
                rare = seen[v] * b / z
                crossing += weight * (1 - rare if seen[u] else rare) / 2
        value = crossing * t / (2 - t)
        second += mass * value**2
        mean += mass * value
    check(mean == z - b, "weighted gradient")
    return 2 * (second - mean**2), cap


def verify(s, epsilon, t):
    check(0 < t < 1 - s and 0 < epsilon < 1, "example")
    z = epsilon / (s + (1 - s) * epsilon)
    b = z * (1 - t) / (1 - z * t)
    observed = together((epsilon, 1 - epsilon), s, (1, s), (1 - t, s))
    hit, first = 0, 0
    for (order, i, j), weight in observed.items():
        check((0 in order) == (i == 0), "student")
        check(j != 0 or i == 0, "teacher")
        hit += weight * (0 in order)
        first += weight * (j == 0)
    check(hit == z and first == b, "coupled tickets")
    l1, h1 = log_range(1 - t)
    l2, h2 = log_range(1 - z * t)
    low, high = b * l1 - h2, b * h1 - l2
    check(0 < low <= high < low * (1 + F(1, 10**30)), "logarithms")
    for k in (2, 3, 4, 5, 8):
        discovery = 1 - (1 - z) ** k
        lower = 2 * (b - z) ** 2 * (1 / discovery - 1)
        check(lower / low <= F(4, k), "lower bound")
        for edges in designs(k):
            risk, cap = graph(k, z, b, t, edges)
            check(lower <= risk <= cap * low, "graph bounds")
            yield lower * k / (4 * high), risk / (cap * high)


def main():
    for s in (F(1, 1000), F(1, 4), F(1, 2), F(9, 10), F(999, 1000)):
        ratios = list(verify(s, s / 10**9, F(1, 10**8)))
        worst = [min(column) for column in zip(*ratios, strict=True)]
        check(min(worst) > 1 - F(1, 10**7), "loose finite instance")
        print(s, len(ratios), *(float(a) for a in worst))


if __name__ == "__main__":
    main()
