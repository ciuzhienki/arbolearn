"""Predeclared paired screen and descriptive comparisons using exact regret signs."""

from math import comb, fsum, sqrt
from statistics import NormalDist, fmean, variance

PRIMARY = ("T16", "Tuned", "Adaptive", "ASH", "Resume")
CONTROLS = (*PRIMARY, "Matched", "Drawn", "Cycle")
Z = NormalDist().inv_cdf(1 - 0.025 / 20)


def upper(errors, n=128, tail=0.025 / 80):
    """Clopper-Pearson one-sided upper limit."""
    if errors == n:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(60):
        p = 0.5 * (low + high)
        cdf = fsum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(errors + 1))
        if cdf > tail:
            low = p
        else:
            high = p
    return high


def screen(groups):
    n = len(groups[0])
    avg = fmean(fmean(values) for values in groups)
    se = sqrt(fsum(variance(values) for values in groups) / n) / len(groups)
    return avg, se, avg - Z * se, avg + Z * se


def harms(records):
    forward = sum(10 * d < -q for d, q, *_ in records)
    reverse = sum(10 * d > q for d, q, *_ in records)
    return forward, reverse, upper(forward, len(records))


def verdict(deltas, budget, control, tasks):
    values = []
    limits = []
    family_means = []
    for family in tasks:
        family_groups = []
        for panel in ("a", "b"):
            group = deltas[panel, family, budget, control]
            family_groups.append([d / q for d, q, *_ in group])
            limits.append(harms(group)[2])
        values.extend(family_groups)
        family_means.append(fmean(map(fmean, family_groups)))
    first, second = (fmean(map(fmean, values[j::2])) for j in (0, 1))
    avg, se, lo, hi = screen(values)
    nonzero = sum(x != 0 for group in values for x in group)
    tests = {
        "signal": se > 0 and nonzero >= 32,
        "panels": min(first, second) > 0,
        "gain": lo > 0.005,
        "floor": min(family_means) >= -0.02,
        "harm": max(limits) < 0.10,
    }
    status = ",".join(k for k, v in tests.items() if not v) or "pass"
    if control not in PRIMARY:
        status = "descriptive"
    return [
        budget,
        control,
        nonzero,
        first,
        second,
        avg,
        se,
        lo,
        hi,
        min(family_means),
        max(limits),
        status,
    ]
