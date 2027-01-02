"""Paired Student tests, exact binomial limits, and Holm correction."""

import math
from dataclasses import dataclass
from functools import cache

from plan import require


def probability(t, df):
    """Two-sided Student probability by integrating powers of cosine."""

    require(df > 0 and math.isfinite(t), "invalid Student statistic")
    if abs(t) > 4:
        # In the far tail integrate the beta density directly to avoid subtracting two numbers near one.
        a = df / 2
        x = df / (df + t * t)
        log_beta = math.lgamma(a) + math.lgamma(0.5) - math.lgamma(a + 0.5)
        term = total = 1 / a
        for k in range(10000):
            term *= x * (k + 0.5) * (a + k) / ((k + 1) * (a + k + 1))
            total += term
            if term < total * 1e-16:
                return x**a * math.exp(-log_beta) * total
        raise ValueError("Student series did not converge")
    angle = math.atan(abs(t) / math.sqrt(df))
    sine, cosine = math.sin(angle), math.cos(angle)
    power = df - 1
    integral, scale = (sine, 1.0) if power % 2 else (angle, math.pi / 2)
    for i in range(2 + power % 2, power + 1, 2):
        integral = ((i - 1) * integral + sine * cosine ** (i - 1)) / i
        scale *= (i - 1) / i
    return max(0.0, 1 - integral / scale)


@cache
def critical(df):
    low, high = 0.0, 16.0
    for _ in range(60):
        t = (low + high) / 2
        if probability(t, df) > 0.05:
            low = t
        else:
            high = t
    return (low + high) / 2


@dataclass
class Estimate:
    mean: float
    lo: float
    hi: float
    p: float


def paired(values, margin=None):
    n = len(values)
    require(n >= 2 and all(map(math.isfinite, values)), "invalid paired sample")
    center = math.fsum(values) / n
    if min(values) == max(values):
        return Estimate(center, center, center, 1.0)
    se = math.sqrt(math.fsum((x - center) ** 2 for x in values) / (n * (n - 1)))
    half = critical(n - 1) * se
    t = (center - (margin or 0.0)) / se
    p = probability(t, n - 1)
    if margin is not None:
        p = p / 2 if t <= 0 else 1 - p / 2
    return Estimate(center, center - half, center + half, p)


@cache
def upper(events, n):
    """One-sided exact 95% binomial upper confidence bound."""

    require(0 <= events <= n and n > 0, "invalid binomial sample")
    if events == 0:
        return 1 - 0.05 ** (1 / n)
    if events == n:
        return 1.0
    coeff = [math.comb(n, j) for j in range(events + 1)]
    low, high = 0.0, 1.0
    for _ in range(60):
        x = (low + high) / 2
        p = math.fsum(c * x**j * (1 - x) ** (n - j) for j, c in enumerate(coeff))
        if p > 0.05:
            low = x
        else:
            high = x
    return (low + high) / 2


def holm(raw):
    result = {}
    last = 0.0
    for i, key in enumerate(sorted(raw, key=raw.__getitem__)):
        p = raw[key]
        require(0.0 <= p <= 1.0, "invalid probability")
        last = max(last, min(1.0, p * (len(raw) - i)))
        result[key] = last
    return result
