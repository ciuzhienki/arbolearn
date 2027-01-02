"""Exact finite laws for the noise and design variance of a score difference."""

from fractions import Fraction as F
from itertools import combinations, product
from math import prod
from typing import NamedTuple


class Atom(NamedTuple):
    a: F
    b: F
    mean: F
    variance: F

    @property
    def delta(self):
        return F(self.a - self.b, self.a + self.b)

    @property
    def mass(self):
        return F(self.a + self.b, 2)


class Moments(NamedTuple):
    gap: F
    r: F
    optimal: F
    overlap: F


class Error(NamedTuple):
    bias: F
    design: F
    noise: F
    residual: F

    @property
    def total(self):
        return self.design + self.noise


def moments(law):
    if sum(x.a for x in law) != 1 or sum(x.b for x in law) != 1:
        raise ValueError("each action needs a distribution")
    for x in law:
        if any(type(value) not in (F, int) for value in x):
            raise ValueError("need exact rational inputs")
        if min(x.a, x.b, x.variance) < 0 or x.mass == 0:
            raise ValueError("invalid atom")
    gap = sum((x.a - x.b) * x.mean for x in law)
    r = sum(x.mass * x.delta**2 for x in law)
    numerator = sum(x.mass * x.delta**2 * x.mean for x in law)
    rest = sum(x.mass * x.mean for x in law) - numerator
    return Moments(gap, r, numerator / r if r else 0, rest / (1 - r) if r < 1 else 0)


def draws(law, m):
    """List the independent samples with A in the first m slots."""
    if m not in (1, 2):
        raise ValueError("only one or two samples per action in the examples")
    for sample in product(law, repeat=2 * m):
        p = prod(x.a for x in sample[:m]) * prod(x.b for x in sample[m:])
        if p:
            yield sample, F(p)


def pair_factors(law):
    """Compute both expectations under independent mixture draws."""
    factor = remainder = F(0)
    for x, y in product(law, repeat=2):
        a, b = x.delta, y.delta
        mass = x.mass * y.mass
        if a * b == 1:
            remainder += 2 * mass
        else:
            factor += mass * (a - b) ** 2 / (1 - a * b)
            remainder += mass * (a * b) ** 2 * (2 - a**2 - b**2) / (1 - a * b)
    return factor, remainder


def _assignments(sample, groups):
    """Average signed slot indicators over admissible subsets assigned to A."""
    total = F(0)
    sums = [F(0)] * len(sample)
    m = len(sample) // 2
    for selected in groups:
        p = prod(x.a if i in selected else x.b for i, x in enumerate(sample))
        total += p
        for i in range(len(sample)):
            sums[i] += p if i in selected else -p
    return tuple(v / (total * m) for v in sums)


def coefficients(sample, r):
    n = len(sample)
    m = n // 2
    z = tuple(x.delta for x in sample)
    avg = sum(z) / n
    r_hat = sum(d * d for d in z) / n

    # Balance centered with the empirical mean weighted by 1 - delta squared.
    scale = avg / (1 - r_hat) if r_hat < 1 else F(0)

    def cov(moment):
        return tuple(2 * (d - avg) / (n - 1 + moment) for d in z)

    return {
        "Direct": (F(1, m),) * m + (F(-1, m),) * m,
        "All": _assignments(sample, combinations(range(n), m)),
        "Pair": _assignments(sample, product(*((i, i + m) for i in range(m)))),
        "Balance": tuple(d / m for d in z),
        "Row": tuple(2 * (d - avg) / (n * (1 - avg**2)) for d in z),
        "Overlap": tuple((d - scale * (1 - d * d)) / m for d in z),
        "Covariance": cov(r),
        "Sample": cov(r_hat),
    }


def contrast(weights, values):
    return sum(w * y for w, y in zip(weights, values, strict=True))


def study(law, m, center=0):
    """Separate the two variance terms and the distance from centered Balance."""
    p = moments(law)
    totals = {}
    for sample, mass in draws(law, m):
        weights = coefficients(sample, p.r)
        b = weights["Balance"]
        centered = tuple(x.mean - center for x in sample)
        y = tuple(x.mean for x in sample)
        variance = tuple(x.variance for x in sample)
        for name, w in weights.items():
            mean = contrast(w, centered if name == "Balance" else y)
            noise = contrast((a * a for a in w), variance)
            residual = (mean - contrast(b, centered)) ** 2 + contrast(
                ((u - v) ** 2 for u, v in zip(w, b, strict=True)), variance
            )
            terms = mean, mean**2, noise, residual
            row = totals.setdefault(name, [F(0)] * 4)
            for i, term in enumerate(terms):
                row[i] += mass * term
    return {
        name: Error(avg - p.gap, square - avg**2, noise, distance)
        for name, (avg, square, noise, distance) in totals.items()
    }


def rates(law, m, cost, amplitude):
    """Integrate the probability of the correct greedy choice over both signs."""
    p = moments(law)
    if any(x.variance != amplitude**2 for x in law):
        raise ValueError("use a common noise magnitude")
    totals = {}
    for sample, mass in draws(law, m):
        weights = coefficients(sample, p.r)
        for signs in product((-1, 1), repeat=len(sample)):
            y = tuple(
                x.mean + e * amplitude for x, e in zip(sample, signs, strict=True)
            )
            scores = {name: contrast(w, y) for name, w in weights.items()}
            scores["Oracle"] = contrast(weights["Balance"], (v - p.optimal for v in y))
            for name, score in scores.items():
                hit = (score > cost) == (p.gap > cost)
                totals[name] = totals.get(name, 0) + hit * mass / 2 ** len(sample)
    return totals
