"""Population calculations for one terminal choice from binary observations."""

from fractions import Fraction as Q
from itertools import product
from math import isqrt

POINTS = {
    "Strong": (Q(19, 20), Q(4, 5)),
    "Middle": (Q(9, 10), Q(2, 3)),
    "Moderate": (Q(7, 10), Q(3, 5)),
    "Fast": (Q(1, 2), Q(1, 2)),
    "Faint": (Q(9, 10), Q(1, 10)),
    "Fresh": (Q(0), Q(1, 2)),
}
HIDDEN, PAIR, LINEAR, LAST = range(4)
SIGNS = (-1, 1)


def forecasts(n, rho, q):
    """Yield the four forecasts at each length, in lexicographic history order."""
    zero = rho * 0
    block = [(zero,) * 4]
    variance = q
    for _ in range(n):
        if q == 1:
            # A fitted law can assign zero mass to a later observed history.
            block = [(rho * u,) * 4 for _ in block for u in SIGNS]
        else:
            gain = variance / (variance + 1 - q)
            variance = rho**2 * variance * (1 - gain) + q * (1 - rho**2)
            block = [
                (
                    rho * (hidden + q * u) / (1 + hidden * u),
                    rho * (last + q * u) / (1 + last * u),
                    rho * ((1 - gain) * linear + gain * u),
                    rho * q * u,
                )
                for hidden, _, linear, last in block
                for u in SIGNS
            ]
        yield block


def population(n, rho, q, law=HIDDEN):
    """Each conditional mean also defines a law of the next observation."""
    masses = [Q(1)]
    previous = [(Q(0),) * 4]
    for block in forecasts(n, rho, q):
        masses = [
            weight * (1 + row[law] * u) / 2
            for weight, row in zip(masses, previous, strict=True)
            for u in SIGNS
        ]
        previous = block
    if sum(masses) != 1 or min(masses) < 0:
        raise ValueError("invalid probability mass")
    return dict(
        zip(product(SIGNS, repeat=n), zip(masses, previous, strict=True), strict=True)
    )


def one_bit(rows):
    """Allow arbitrary computation before compressing the prefix to one bit."""
    cells = sorted((row[HIDDEN], p) for p, row in rows.values())
    first = sum(g * p for g, p in cells)
    second = sum(g * g * p for g, p in cells)
    best = first**2
    mass = total = 0
    for g, p in cells:
        mass += p
        total += g * p
        if 0 < mass < 1:
            best = max(best, total**2 / mass + (first - total) ** 2 / (1 - mass))
    return (second - best) / 8


def known(rows):
    loss = [
        sum(p * (row[HIDDEN] - row[i]) ** 2 for p, row in rows.values()) / 8
        for i in (PAIR, LINEAR, LAST)
    ]
    zero = sum(p * row[HIDDEN] ** 2 for p, row in rows.values()) / 8
    return [*loss, zero, one_bit(rows)]


def ambiguity(n, rho, q, other):
    """Loss of a mismatched rule and irreducible Bayes regret for a fair prior."""
    hidden = population(n, rho, q)
    alternate = population(n, rho, q, other)
    left = right = both = Q(0)
    for history, (p, row) in hidden.items():
        diff = (row[HIDDEN] - row[other]) ** 2
        mass = alternate[history][0]
        left += p * diff
        right += mass * diff
        if p + mass:
            both += p * mass * diff / (p + mass)
    return left / 8, right / 8, both / 16


PRECISION = 10**22


def root_down(x):
    return Q(isqrt(x.numerator * PRECISION**2 // x.denominator), PRECISION)


def overlap(rho, q, other):
    """Total variation and a lower bound on affinity for one four-step record."""
    hidden = population(4, rho, q)
    alternate = population(4, rho, q, other)
    tv = affinity = Q(0)
    for h, (p, _) in hidden.items():
        mass = alternate[h][0]
        tv += abs(p - mass) / 2
        affinity += root_down(p * mass)
    return tv, Q(1) if tv == 0 else affinity


def remaining(affinity, records):
    """A guaranteed fraction of the no-information risk after independent logs."""
    if affinity == 1:
        return Q(1)
    upper = root_down(1 - affinity ** (2 * records)) + Q(1, PRECISION)
    return max(Q(0), 1 - upper)
