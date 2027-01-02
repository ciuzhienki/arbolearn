"""Paired contrasts and exact binomial tail gates for the follow-up."""

import math
import random
import statistics

from data import require

PAIRS = (
    ("uniform", "fixed"),
    ("blend", "uniform"),
    ("blend", "fixed"),
    ("shrink", "uniform"),
    ("shrink", "fixed"),
    ("shrink", "blend"),
)
ALPHA = 0.025 / (2 * 36)
Z = statistics.NormalDist().inv_cdf(1 - ALPHA)
USEFUL = 0.0005
SEVERE = 0.025
SCALE = 1 << 42
OFFSET = 16 * SCALE
BITS = 64
MASK = (1 << BITS) - 1


def columns(samples):
    """Pack independent columns in disjoint fields for fast sums of a common bootstrap draw."""
    n = len(samples[0])
    require(n > 0 and n % 2 == 0 and n * 2 * OFFSET <= 1 << BITS, "invalid panel size")
    encoded = []
    for row in zip(*samples, strict=True):
        value = 0
        for j, x in enumerate(row):
            digit = OFFSET + round(SCALE * x)
            require(0 <= digit < 2 * OFFSET, "bootstrap field overflow")
            value |= digit << (j * BITS)
        encoded.append(value)
    return encoded[: n // 2], encoded[n // 2 :]


def resampled(samples, draws, seed):
    a, b = columns(samples)
    rng = random.Random(seed)
    choose = rng.choices
    totals = [sum(choose(a, k=len(a))) + sum(choose(b, k=len(b))) for _ in range(draws)]
    n = len(a) + len(b)
    for j in range(len(samples)):
        yield [((value >> (j * BITS)) & MASK) - OFFSET * n for value in totals]


def bootstrap(cells, draws=65536):
    """Each cell supplies three paired differences from the fixed endpoint."""
    samples = [values for cell in cells for values in cell]
    scale = SCALE * len(samples[0])
    ordered = resampled(samples, draws, 6170)
    tail = int(ALPHA * draws)
    for _ in cells:
        uniform, blend, shrink = next(ordered), next(ordered), next(ordered)
        for left, right in (
            (uniform, None),
            (blend, uniform),
            (blend, None),
            (shrink, uniform),
            (shrink, None),
            (shrink, blend),
        ):
            changes = sorted(
                left
                if right is None
                else [a - b for a, b in zip(left, right, strict=True)]
            )
            yield changes[tail] / scale, changes[-tail - 1] / scale


def upper(k, n):
    """Invert the exact binomial CDF from its largest term on the upper side of the sample rate."""
    if k == 0:
        return -math.expm1(math.log(ALPHA) / n)
    if k == n:
        return 1.0
    factor = math.log(math.comb(n, k))
    low, high = k / n, 1.0
    for _ in range(55):
        p = (low + high) / 2
        if p == 1:
            break
        peak = math.exp(factor + k * math.log(p) + (n - k) * math.log1p(-p))
        total = term = 1.0
        for i in range(k, 0, -1):
            term *= i * (1 - p) / ((n - i + 1) * p)
            total += term
            if term < 1e-18:
                break
        if peak * total > ALPHA:
            low = p
        else:
            high = p
    return high


def sides(values):
    wins = sum(d > 1e-10 for d in values)
    losses = sum(d < -1e-10 for d in values)
    severe = sum(d <= -SEVERE for d in values)
    reverse = sum(d >= SEVERE for d in values)
    return (
        wins,
        len(values) - wins - losses,
        losses,
        min(values),
        max(values),
        severe,
        reverse,
    )


def verdict(values, limits):
    n = len(values)
    m = statistics.fmean(values)
    a, b = statistics.fmean(values[: n // 2]), statistics.fmean(values[n // 2 :])
    radius = Z * statistics.stdev(values) / math.sqrt(n)
    lo, hi = m - radius, m + radius
    lower, upper_end = min(lo, limits[0]), max(hi, limits[1])
    counts = sides(values)
    risk, opposite = upper(counts[-2], n), upper(counts[-1], n)
    if lower > USEFUL and min(a, b) > 0:
        status = "gain" if risk < 0.01 else "forward_risk"
    elif upper_end < -USEFUL and max(a, b) < 0:
        status = "loss" if opposite < 0.01 else "reverse_risk"
    elif lower > -USEFUL and upper_end < USEFUL:
        status = "parity" if max(risk, opposite) < 0.01 else "risk"
    elif upper_end < USEFUL:
        status = "no_useful_gain"
    else:
        status = "open"
    return n, m, a, b, lo, hi, *limits, *counts, risk, opposite, status
