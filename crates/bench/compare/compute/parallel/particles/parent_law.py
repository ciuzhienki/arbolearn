"""Exact parent counts and label survival after a single selection step."""

from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import pairwise
from math import ceil
from typing import NamedTuple

HALF = Q(1, 2)
WARNING = Q(1, 8)
PRIOR = (Q(7, 8), Q(1, 8), Q(1, 8))
TILT = (1, 2, HALF)
STATES = range(3)
ZERO = (0, 0, 0)
FIXED = ("Direct", "Keep", "Fixed")
METHODS = (
    *FIXED,
    "Pool",
    "Local",
    "Guard",
    "Route",
    "Strat",
    "Trigger",
    "Policy",
    "Interleave",
    "Raw",
    "Ratio",
)


class Plan(NamedTuple):
    children: dict
    mass: tuple
    before: Q
    retained: Q
    offsets: int


def check(condition, message):
    if not condition:
        raise ValueError(message)


def combine(a, b):
    result = defaultdict(int)
    for (i, j, k), p in a.items():
        for (x, y, z), q in b.items():
            result[i + x, j + y, k + z] += p * q
    return dict(result)


def systematic(intervals):
    """Integrate counts over every interval on which all labels are constant."""
    limits = {Q(0), Q(1)}
    for _, _, _, end in intervals:
        limits.add(end % 1)
    counts = defaultdict(int)
    for left, right in pairwise(sorted(limits)):
        offset = (left + right) / 2
        row = [0, 0, 0]
        for _, state, start, end in intervals:
            row[state] += ceil(end - offset) - ceil(start - offset)
        counts[tuple(row)] += right - left
    return dict(counts)


def stratified(intervals, slots, missing):
    """Accumulate the state law and each label's probability of zero children."""
    counts = {ZERO: Q(1)}
    for j in range(slots):
        probabilities = defaultdict(int)
        for i, state, start, end in intervals:
            weight = min(end, j + 1) - max(start, j)
            if weight > 0:
                probabilities[tuple(int(s == state) for s in STATES)] += weight
                missing[i] *= 1 - weight
        counts = combine(counts, probabilities)
    return counts


def select(labels, weights, pools, independent):
    """Return the law, label means, label survival count, and uniform draw count."""
    check(
        0 < len(labels) == len(weights)
        and all(s in STATES for s in labels)
        and all(w > 0 for w in weights),
        "support",
    )
    missing = [Q(1)] * len(labels)
    means = [Q(0)] * len(labels)
    counts = {ZERO: Q(1)}
    offsets = 0
    for slots, states in pools:
        indices = [i for i, state in enumerate(labels) if state in states]
        check(slots > 0 and indices, "empty pool")
        scale = Q(slots, sum(weights[i] for i in indices))
        intervals = []
        start = Q(0)
        for i in indices:
            mean = scale * weights[i]
            means[i] += mean
            intervals.append((i, labels[i], start, start + mean))
            start += mean
            if not independent:
                missing[i] *= max(0, 1 - mean)
        check(start == slots, "incomplete pool")
        if independent:
            law = stratified(intervals, slots, missing)
            offsets += slots
        else:
            law = systematic(intervals)
            offsets += 1
        counts = combine(counts, law)
    check(all(c > 0 for c in means), "unsupported label")
    check(sum(counts.values()) == 1, "offspring probability")
    for state in STATES:
        expected = sum(c for i, c in enumerate(means) if labels[i] == state)
        check(sum(k[state] * p for k, p in counts.items()) == expected, "slot means")
    return counts, means, len(labels) - sum(missing), offsets


def ess_fraction(weights, counts):
    """Effective sample size divided by the number of slots."""
    total = sum(counts[s] * weights[s] for s in STATES)
    squared = sum(counts[s] * weights[s] ** 2 for s in STATES)
    return total**2 / (sum(counts) * squared)


@cache
def plan(n, warned, method):
    check(method in METHODS and n >= 2 and 0 <= warned <= n, "parent case")
    labels = (0,) * n + (1,) * (n - warned) + (2,) * warned
    if method == "Interleave":
        labels = tuple(
            s for pair in zip(labels[:n], labels[n:], strict=True) for s in pair
        )
    proposal = WARNING if method == "Direct" else HALF
    ratio = (1, (1 - WARNING) / (1 - proposal), WARNING / proposal)
    mass = tuple(PRIOR[s] * ratio[s] / n for s in STATES)
    tilted = tuple(mass[s] * (1 if method == "Policy" else TILT[s]) for s in STATES)
    initial = (n, n - warned, warned)
    before = ess_fraction(tilted, initial)
    if method in FIXED or (method == "Trigger" and before >= Q(3, 4)):
        return Plan({initial: Q(1)}, mass, before, Q(2 * n), 0)

    if method == "Pool":
        pools = [(2 * n, STATES)]
    elif method == "Local":
        pools = [(n, (0,)), (n, (1, 2))]
    else:
        if method == "Route":
            groups = [(s,) for s in STATES if initial[s]]
        else:
            groups = [(0,), (1, 2)]
        pools = [(1, group) for group in groups] + [(2 * n - len(groups), STATES)]
    law, means, retained, offsets = select(
        labels, [tilted[s] for s in labels], pools, method == "Strat"
    )
    check(all(sum(row) == 2 * n for row in law), "width")
    child = [Q(0)] * 3
    for i, state in enumerate(labels):
        value = mass[state] / means[i]
        check(child[state] in (0, value), "nonexchangeable mass")
        child[state] = value
    return Plan(law, tuple(child), before, retained, offsets)
