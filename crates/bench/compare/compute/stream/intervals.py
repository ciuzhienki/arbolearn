"""Paired inference over clusters of two reciprocal schedules."""

import math
import random
import statistics as st
from array import array
from operator import itemgetter

from records import require

TESTS = 48
TAIL = 0.05 / (2 * TESTS)
BOOTSTRAP = 200_000
SEED = 19420128


def student_tail(value, freedom):
    """Use the tangent substitution for Student's statistic. For odd degrees of freedom integrate even powers of cosine."""
    require(
        freedom >= 1 and freedom % 2 == 1 and value >= 0,
        "odd degrees and nonnegative t required",
    )
    theta = math.atan(value / math.sqrt(freedom))
    sine, cosine = math.sin(theta), math.cos(theta)
    numerator, denominator = math.pi / 2 - theta, math.pi
    for degree in range(2, freedom, 2):
        numerator = ((degree - 1) * numerator - sine * cosine ** (degree - 1)) / degree
        denominator *= (degree - 1) / degree
    return numerator / denominator


def inverse(tail, alpha, upper):
    lo, hi = 0.0, upper
    require(tail(lo) >= alpha >= tail(hi), "unbracketed threshold")
    for _ in range(80):
        mid = (lo + hi) / 2
        if tail(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def critical(n, tail=TAIL):
    return inverse(lambda x: student_tail(x, n - 1), tail, 100.0)


def upper_loss(k, n):
    require(0 <= k <= n and n > 0, "loss count")
    if k == n:
        return 1.0
    factors = [math.comb(n, j) for j in range(k + 1)]

    def tail(p):
        return math.fsum(f * p**j * (1 - p) ** (n - j) for j, f in enumerate(factors))

    return inverse(tail, 2 * TAIL, 1.0)


def clusters(differences):
    require(len(differences) % 2 == 0, "unpaired seeds")
    return [
        (a + b) / 2 for a, b in zip(differences[::2], differences[1::2], strict=True)
    ]


def counts(differences):
    wins = sum(x > 1e-10 for x in differences)
    losses = sum(x < -1e-10 for x in differences)
    return wins, len(differences) - wins - losses, losses, min(differences)


def bootstrap(groups, draws=BOOTSTRAP, alpha=TAIL):
    """Apply each sample to all contrasts sharing a schedule of clusters."""
    keys = tuple(groups)
    vectors = [groups[key] for key in keys]
    n = len(vectors[0])
    require(n >= 2 and all(len(v) == n for v in vectors), "inconsistent clusters")
    bounds = [array("d") for _ in keys]
    rng = random.Random(SEED)
    population = range(n)
    for _ in range(draws):
        select = itemgetter(*rng.choices(population, k=n))
        for vector, values in zip(vectors, bounds, strict=True):
            values.append(sum(select(vector)) / n)
    rank = math.floor(alpha * draws)
    result = {}
    for key, values in zip(keys, bounds, strict=True):
        ordered = sorted(values)
        result[key] = (ordered[rank], ordered[-rank - 1])
    return result


def inference(differences, threshold, percentile):
    require(len(differences) == 384, "incorrect blind size")
    paired = clusters(differences)
    n = len(paired)
    center = st.fmean(paired)
    se = st.stdev(paired) / math.sqrt(n)
    half = critical(n) * se
    a, b = st.fmean(paired[: n // 2]), st.fmean(paired[n // 2 :])
    lower, upper = center - half, center + half
    severe = [d < -threshold for d in differences]
    events = sum(x or y for x, y in zip(severe[::2], severe[1::2], strict=True))
    limit = upper_loss(events, n)
    positive = se > 0 and min(a, b, lower, percentile[0]) > 0
    return (
        a,
        b,
        center,
        se,
        lower,
        upper,
        *percentile,
        *counts(differences),
        sum(severe),
        events,
        limit,
        int(positive),
        int(positive and limit < 0.05),
    )
