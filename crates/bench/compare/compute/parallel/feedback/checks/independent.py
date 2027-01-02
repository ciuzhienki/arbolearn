"""Small-menu checks without the suffix recurrence or floating bisection."""

import itertools
import math
import sys
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle import check, clip, normalize, tickets


def project(p, s, r):
    """Enumerate all faces. Solve for a weighted geometric mean on each face."""
    ratio = tuple(v / q for v, q in zip(r, p, strict=True))
    if max(ratio) * s <= min(ratio):
        return tuple(v * s / min(ratio) for v in ratio)
    points = sorted({v for h in ratio for v in (h, h / s)})

    def decimal(t):
        return Decimal(t.numerator) / t.denominator

    with localcontext() as ctx:
        ctx.prec = 48
        for lo, hi in itertools.pairwise(points):
            terms = []
            for v, q in zip(ratio, p, strict=True):
                if v / s <= lo:
                    terms.append((decimal(q * s), decimal(v / s)))
                elif v >= hi:
                    terms.append((decimal(q), decimal(v)))
            if not terms:
                continue
            z = sum(mass * value.ln() for mass, value in terms)
            t = F((z / sum(mass for mass, _ in terms)).exp())
            if lo * (1 - F(1, 10**40)) <= t <= hi * (1 + F(1, 10**40)):
                return tuple(clip(h / t, s, 1) for h in ratio)
    raise ArithmeticError("projection found no feasible interval")


@lru_cache(maxsize=16)
def distributions(p, s, x):
    joint = tickets(p, s, x)
    by_order = {}
    for (order, accepted), prob in joint.items():
        by_order.setdefault(order, [F(0)] * len(p))[accepted] += prob
    return {k: normalize(v) for k, v in by_order.items()}


def pair_labels(p, s, x, m, lists):
    """Explicitly integrate orientations, teacher assignments, and list pairings."""
    base = normalize([a * b for a, b in zip(p, m, strict=True)])
    model = distributions(p, s, m)
    teacher = distributions(p, s, x)
    value = list(base)
    both = [tuple(dict.fromkeys(row)) for row in lists]
    rev = [tuple(dict.fromkeys(reversed(row))) for row in lists]
    count = len(lists) * (len(lists) - 1)
    first = list(base)
    for i, j in itertools.permutations(range(len(lists)), 2):
        for a, b in itertools.product((both[i], rev[i]), (both[j], rev[j])):
            for u, v in itertools.product(a, b):
                if u == v:
                    continue
                mass = model[a][u] * teacher[b][v] / 4
                odds = base[u] * p[v] * x[v] / (base[v] * p[u] * x[u])
                delta = mass * (1 - odds) / (1 + odds)
                value[u] += delta / count
                value[v] -= delta / count
                if (i, j) == (0, 1):
                    first[u] += delta
                    first[v] -= delta
    return tuple(first), tuple(value)


def wanted(p, s, x, r, lists):
    m = project(p, s, r)
    first, all_pairs = pair_labels(p, s, x, m, lists)
    _, prior = pair_labels(p, s, x, (s,) * len(p), lists)
    return first + all_pairs + prior


def divergence(p, q):
    return math.fsum(
        float(a) * math.log(float(a / b)) for a, b in zip(p, q, strict=True)
    )


def check_risk(p, s, x, r):
    m = project(p, s, r)
    u = normalize([a * b for a, b in zip(p, m, strict=True)])
    pi = normalize([a * b for a, b in zip(p, x, strict=True)])
    excess = divergence(pi, r) - divergence(pi, u) - divergence(u, r)
    check(excess >= -1e-13, "projection inequality")
    mean = list(u)
    second = 0
    for i, j in itertools.permutations(range(len(p)), 2):
        a = x[i] * m[j]
        b = x[j] * m[i]
        shift = (a - b) / (a + b)
        prob = u[i] * pi[j]
        mean[i] += prob * shift
        mean[j] -= prob * shift
        second += prob * shift**2
    check(tuple(mean) == pi, "pair bias")
    check(float(second) <= 9 * divergence(pi, u) / 8 + 1e-14, "variance")
    if r == pi:
        check(second == 0, "noise at agreement")
