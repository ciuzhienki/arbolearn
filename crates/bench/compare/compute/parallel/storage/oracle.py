"""Exact costs and risks under fixed feedback and optimal recourse."""

from functools import cache
from typing import NamedTuple

STEPS = 24
DEN = 4096**STEPS
BITS = DEN.bit_length()
LANE = (1 << BITS) - 1
# The largest possible hourly deficit is 22. The last cumulative probability is one.
ONES = sum(1 << (BITS * k) for k in range(22))
HOURS = (0, 6, 12, 18)
RATES = (1, 4)
STATES = tuple((b, g, w) for b in range(32) for g in range(8) for w in range(2))


class Value(NamedTuple):
    cost: int
    optimal: int
    count: int
    clean: int
    cumulative: int


class Score(NamedTuple):
    cost: int
    recourse: int
    shortfall: int
    repeat: int
    spike: int
    tail: int


def tariff(t):
    if t < 6:
        return 3, 2
    if 6 <= t <= 8 or 17 <= t <= 21:
        return 5, 6
    return 4, 4


def feedback(t, b, g, w):
    target = tariff(t)[0] + w + min(2, max(-2, (12 - b) // 4))
    return min(7, g + 1, max(0, g - 1, target))


def expectation(t, b, u, w, q, child, unit):
    """Leave the ramp term out to reuse the row for all previous outputs."""
    load, price = tariff(t)
    masses = (128, 256, 128 - q, q)
    warm = 6 if w else 1
    cost = optimal = count = clean = cumulative = 0
    for noise, mass in zip((-1, 0, 1, 16), masses, strict=True):
        x = b + u - load - w - noise
        deficit = max(0, -x)
        base = (min(31, max(0, x)) * 8 + u) * 2
        step = price * u + 2 * max(0, x - 31) + 256 * (deficit > 0) + 32 * deficit
        immediate = step * unit
        for bit, weight in enumerate((8 - warm, warm)):
            k = mass * weight
            after = child[base + bit]
            cost += k * (after.cost + immediate)
            optimal += k * (after.optimal + immediate)
            count += k * (after.count + (unit if deficit else 0))
            if noise != 16 or not deficit:
                clean += k * after.clean
            # Each field holds at most DEN. Truncate thresholds below the new loss.
            off = BITS * deficit
            cumulative += k * ((after.cumulative >> off) << off)
    return Value(cost, optimal, count, clean, cumulative)


def score(base, ramp, den):
    peak = base.cumulative
    failure = den - (peak & LANE)
    tail = 0
    for _ in range(22):
        tail += min(den, 20 * (den - (peak & LANE)))
        peak >>= BITS
    return Score(
        base.cost + ramp,
        base.optimal + ramp,
        failure,
        base.count - failure,
        den - base.clean,
        tail,
    )


def solve(hour, q, horizon=STEPS):
    """Use integer numerators with a common denominator of 4096 per step."""
    child = [Value(-3 * b, -3 * b, 0, 1, ONES) for b, _, _ in STATES]
    unit = 1
    for k in reversed(range(horizon)):
        t = (hour + k) % 24
        base = [expectation(t, b, u, w, q, child, unit) for b, u, w in STATES]
        unit *= 4096
        if k == 0:
            break
        child = []
        for b, g, w in STATES:
            u = feedback(t, b, g, w)
            first = b * 16 + w
            chosen = base[first + 2 * u]
            best = min(
                base[first + 2 * a].optimal + (a - g) ** 2 * unit for a in range(8)
            )
            child.append(Value(chosen.cost + (u - g) ** 2 * unit, best, *chosen[2:]))
    return {
        (hour, b, g, w): tuple(
            score(base[b * 16 + 2 * a + w], (a - g) ** 2 * unit, unit) for a in range(8)
        )
        for b, g, w in STATES
    }


@cache
def labels():
    return {
        (state, q): row
        for q in RATES
        for t in HOURS
        for state, row in solve(t, q).items()
    }


def bound(rows):
    worst = max(max(x.cost for x in r) - min(x.cost for x in r) for r in rows.values())
    return (worst + DEN - 1) // DEN


def allocation(rows):
    """Set repeat counts before seeing any sampled decisions."""
    plan = []
    unit = 2 * DEN * 127
    for t in HOURS:
        for b, g, w in STATES:
            span = 0
            for q in RATES:
                row = rows[(t, b, g, w), q]
                span += max(x.cost for x in row) - min(x.cost for x in row)
            plan.append(max(1, (span + unit - 1) // unit))
    return plan
