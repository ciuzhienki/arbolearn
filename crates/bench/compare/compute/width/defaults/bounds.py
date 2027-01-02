"""Paired bounded gains, exact harm thresholds, and time-series diagnostics."""

import math
from collections import Counter
from functools import lru_cache
from statistics import NormalDist, fmean, stdev

from records import require

MULTIPLIER = 1800
TAIL = NormalDist().inv_cdf(1 - 1 / MULTIPLIER)
BETS = (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 5)


def lower(values, multiplier=MULTIPLIER):
    counts = Counter(values)
    require(counts and -2 <= min(counts) <= max(counts) <= 2, "payoff support")
    target = math.log(multiplier * len(BETS))
    lo, hi = -2.0, 2.0
    for _ in range(48):
        m = (lo + hi) / 2
        logs = [
            math.fsum(n * math.log1p(t * (d - m)) for d, n in counts.items())
            for t in BETS
        ]
        peak = max(logs)
        if peak + math.log(math.fsum(math.exp(x - peak) for x in logs)) >= target:
            lo = m
        else:
            hi = m
    return max(-2.0, lo - 1e-12)


def interval(values):
    mean = fmean(values)
    margin = 1.96 * stdev(values) / math.sqrt(len(values))
    return mean, mean - margin, mean + margin


def threshold(k, n):
    """Compare the exact binomial CDF at 1/20 against the one-sided tail."""
    if n == 0 or k * 20 >= n:
        return False
    term = total = 19**n
    for j in range(1, k + 1):
        term = term * (n + 1 - j) // (19 * j)
        total += term
    return total * MULTIPLIER < 20**n


@lru_cache(maxsize=256)
def upper(k, n):
    require(0 <= k <= n, "harm counts")
    if n == 0:
        return "-"
    if k == n:
        return 1.0
    log_c = math.log(math.comb(n, k))
    lo, hi = k / n, 1.0
    for _ in range(48):
        p = (lo + hi) / 2
        # Sum the lower binomial tail relative to its largest mass at k.
        term = total = 1.0
        for j in range(k, 0, -1):
            term *= (j * (1 - p)) / ((n + 1 - j) * p)
            total += term
            if term < 1e-17:
                break
        cdf = log_c + k * math.log(p) + (n - k) * math.log1p(-p) + math.log(total)
        if cdf < -math.log(MULTIPLIER):
            hi = p
        else:
            lo = p
    require((hi < 0.05) == threshold(k, n), "exact risk threshold")
    return hi


def variance(xs, lag):
    """HAC variance of a sum via padded sliding windows with Bartlett weights."""
    mean = fmean(xs)
    r = [x - mean for x in xs]
    width = lag + 1
    run = total = 0.0
    for i in range(len(xs) + lag):
        if i < len(xs):
            run += r[i]
        if i >= width:
            run -= r[i - width]
        total += run * run
    return total / width


def clock(arms, percent):
    # Use integer centi-nanoseconds until centering.
    series = [[percent * y.ns - 100 * x.ns for x, y in group] for group in arms]
    means = [fmean(s) / 100 for s in series]
    n = sum(map(len, arms))
    mean = sum(map(sum, series)) / (100 * n)
    variances = [math.fsum(variance(s, lag) for s in series) for lag in (8, 16)]
    limits = [mean - TAIL * math.sqrt(v) / (100 * n) for v in variances]
    return (*means, *limits, min(*means, *variances, *limits) > 0)
