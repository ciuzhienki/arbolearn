"""Enumerate joint laws of two roles. Check the rational steps of the sharp bound."""
# usage: python3 -BS sharp.py

import sys
from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from math import fsum, log
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle import check


def laws(n, limit):
    for total in range(n, limit + 1):
        for indices in combinations_with_replacement(range(n * n), total):
            if len({k // n for k in indices}) == len({k % n for k in indices}) == n:
                yield {divmod(k, n): F(indices.count(k), total) for k in set(indices)}


def squared(v):
    return sum(x * x for x in v)


def verify(n, joint):
    support = range(n)
    u = [sum(q for (i, _), q in joint.items() if i == a) for a in support]
    pi = [sum(q for (_, i), q in joint.items() if i == a) for a in support]
    ratio = [y / x for x, y in zip(u, pi, strict=True)]
    delta = [y - x for x, y in zip(u, pi, strict=True)]
    deficit = [max(F(0), -d) for d in delta]
    total = sum(deficit)
    c = [(1 - y) / (1 + y) for y in ratio]
    dist = sum(-a * b for a, b in zip(delta, c, strict=True))
    correction = sum(
        a * max(F(0), b - q) ** 2 for a, b, q in zip(deficit, c, u, strict=True)
    )
    excess = sum(deficit[i] * (1 + ratio[i]) * c[i] ** 2 / 3 for i in support)
    scalar = 0
    h = {}
    for i, j in product(support, repeat=2):
        w = (ratio[i] - ratio[j]) / (ratio[i] + ratio[j])
        scalar += u[i] * pi[j] * w * w
        h[i, j] = [w * ((i == k) - (j == k)) for k in support]
    check(dist - scalar >= dist**2 / 4, "distance slack")
    check(dist >= 2 * total**2 and dist >= correction, "triangle comparison")
    mean = [0] * n
    risk = gain = 0
    # Directly sum centered outcomes. No mark probabilities or Cauchy terms.
    for (i, j), first in joint.items():
        for (k, l), second in joint.items():
            x = h[i, l]
            y = h[k, j]
            q = first * second
            value = [(a + b) / 2 for a, b in zip(x, y, strict=True)]
            for idx in support:
                mean[idx] += q * value[idx]
            risk += q * squared([a - b for a, b in zip(value, delta, strict=True)])
            gain += q * squared([a - b for a, b in zip(x, y, strict=True)]) / 4
    check(mean == delta, "bias")
    check(risk == 2 * scalar - squared(delta) - gain, "variance identity")
    check((4 + 2 * total) * gain >= 3 * correction, "swap saving")
    check(risk <= 2 * dist - excess, "rational envelope")
    kl = fsum(float(pi[i]) * log(float(ratio[i])) for i in support)
    check(float(2 * dist - excess) <= 2 * kl + 1e-14, "scalar envelope")
    return 2 * float(risk) / kl if total else 0.0


def lower(k):
    with localcontext() as ctx:
        ctx.prec = 80
        eps = Decimal("1e-22")
        s = 1 - Decimal("1e-9")
        z = eps / (s + (1 - s) * eps)
        chance = 1 - (1 - z) ** k
        kl = z * (z / eps).ln() + (1 - z) * ((1 - z) / (1 - eps)).ln()
        return 2 * k * (z - eps) ** 2 * (1 / chance - 1) / kl


if __name__ == "__main__":
    for n, limit in ((2, 12), (3, 8), (4, 6)):
        count = 0
        worst = 0.0
        for table in laws(n, limit):
            worst = max(worst, verify(n, table))
            count += 1
        print(n, count, worst, flush=True)
    for k in (2, 3, 4, 32, 1024):
        print("lower", k, float(lower(k)))
