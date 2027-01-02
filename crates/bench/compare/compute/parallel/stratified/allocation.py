"""Allocate whole labels under a fixed cap before drawing any signs."""

from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction
from functools import cache
from math import hypot
from typing import NamedTuple

EPS = 1e-12


class Group(NamedTuple):
    rule: str
    n: int
    labels: int
    weight: float = 1.0


class Plan(NamedTuple):
    groups: tuple[Group, ...]
    offset: float = 0.0

    def costs(self, price):
        labels = sum(g.labels for g in self.groups)
        signs = sum(g.labels * g.n for g in self.groups)
        return labels, signs, labels * price + signs, max(g.n for g in self.groups)


def fixed(budget, price, rule, n):
    return Plan((Group(rule, n, budget // (price + n)),))


@cache
def expansion(t, degree):
    """Coefficients and centered remainder for the moderate grid penalties."""
    if not 0 < t or degree < 1:
        raise ValueError("positive penalty and degree required")
    with localcontext() as ctx:
        ctx.prec = 80 + 2 * degree
        t = D(t)
        c = (1 + t * t).sqrt()
        d = 1 / (c + t)
        coeffs = [1 / (2 * c)]
        for j in range(2, degree + 1):
            coeffs.append(coeffs[-1] * (2 * j - 3) / (2 * j * (1 + t * t)))
        tail = d - sum(coeffs)
        if tail <= 0:
            raise ArithmeticError("insufficient precision for the tail")
        return tuple(coeffs), min(tail, d**3 / 4) / 4, d


def cutoff(budget, price, t):
    if not t > 0 or price < 0 or budget < 2 * (price + 2):
        raise ValueError("need a positive penalty and space for two pairs")
    ratio = (1 + Fraction(t) ** 2) ** 2
    growth = ratio
    k = 1
    while 2 * (k + 1) * (price + k + 2) <= budget and growth * (price + 2) < budget:
        growth *= ratio
        k += 1
    return k


def split(budget, price, t):
    k = cutoff(budget, price, t)
    coeffs, offset, d = expansion(t, k)
    with localcontext() as ctx:
        ctx.prec = 80
        weights = [x / d for x in coeffs[1:]]
        weights.insert(0, 1 - sum(weights, D(0)))
        left = budget - k * (price + k + 1)
        counts = [
            1 + int(left * w // (price + 2 * j)) for j, w in enumerate(weights, 1)
        ]
    remaining = budget - sum(m * (price + 2 * j) for j, m in enumerate(counts, 1))
    counts[0] += remaining // (price + 2)
    groups = tuple(
        Group("Power", 2 * j, m, float(w))
        for j, (m, w) in enumerate(zip(counts, weights, strict=True), 1)
    )
    return Plan(groups, float(offset))


def level_bound(n, t):
    if n == 1:
        return 0.25
    d = 1 / (hypot(1, t) + t)
    return min(d**2 / 16, 3 / (16 * t**2 * n**2))


def halves(budget, price, t):
    """Minimize a distribution-free error bound over contiguous level sets."""
    if not t > 0 or price < 0 or budget < price + 1:
        raise ValueError("empty design or invalid penalty")
    base = [0.0] * (budget + 1)
    plans = [()] * (budget + 1)
    d = 1 / (hypot(1, t) + t)
    best = float("inf")
    n = 1
    required = 0
    while required + price + n <= budget:
        cost = price + n
        v = level_bound(n, t)
        values = [float("inf")] * (budget + 1)
        next_plans = [()] * (budget + 1)
        for cap in range(required + cost, budget + 1):
            for m in range(1, (cap - required) // cost + 1):
                left = cap - m * cost
                score = v / m + base[left]
                if score < values[cap] - EPS:
                    values[cap] = score
                    next_plans[cap] = (*plans[left], Group("Half", n, m))
        required += cost
        base, plans = values, next_plans
        risk = base[budget] + min(d / 2, 1 / (4 * t * n)) ** 2
        if risk < best - EPS:
            best, winner = risk, Plan(plans[budget])
        n *= 2
    return winner


def uncapped_degree(down):
    """First passage of a walk with downward probability (1 + t/c)/2."""
    live = 1
    steps_down = 0
    while live:
        if down():
            live -= 1
            steps_down += 1
        else:
            live += 1
    return steps_down
