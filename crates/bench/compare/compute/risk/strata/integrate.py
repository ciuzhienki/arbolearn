"""Propagate integer weights for complete paths and independent column permutations."""

from collections import Counter
from fractions import Fraction as F
from functools import cache
from math import comb, factorial

from skills import CASES, Q, choose, windows

EMPTY = (0, 0)
ZERO = (0, 0, 0, 0)


def column(pair, start, width):
    """Measure the four labels 0, Guard, Dash, and both in a single stratum."""
    (l, r), (s, t) = pair
    end = start + width
    a = max(0, min(r, end) - max(l, start))
    b = max(0, min(t, end) - max(s, start))
    both = max(0, min(r, t, end) - max(l, s, start))
    return width - a - b + both, a - both, b - both, both


def bump(row, i, amount):
    return row[:i] + (row[i] + amount,) + row[i + 1 :]


def counts(weights):
    """Integrate independent categorical draws into their four final counts."""
    out = {ZERO: 1}
    for weight in weights:
        new = Counter()
        for i, n in enumerate(weight):
            if n:
                for row, w in out.items():
                    new[bump(row, i, 1)] += w * n
        out = new
    return out


@cache
def shuffled(old, fresh, cross):
    """Assign a random permutation of labelled columns to fixed previous row states."""
    if old == ZERO:
        return ((ZERO, 1),)
    i = next(i for i, x in enumerate(old) if x)
    out = Counter()
    for j, n in enumerate(fresh):
        if n:
            remaining = shuffled(bump(old, i, -1), bump(fresh, j, -1), cross)
            for row, w in remaining:
                out[bump(row, i ^ j if cross else i | j, 1)] += n * w
    return tuple(out.items())


def joint(states):
    out = Counter()
    for (_, a, b, both), w in states.items():
        out[a + both, b + both] += w
    return out


@cache
def latin(sequence, n, cross):
    if Q % n:
        raise ValueError("unaligned strata")
    width = Q // n
    states = {(n, 0, 0, 0): 1}
    for pair in sequence:
        if column(pair, 0, Q)[0] == Q:
            continue
        hits = counts(column(pair, k * width, width) for k in range(n))
        result = Counter()
        for old, a in states.items():
            for fresh, b in hits.items():
                for row, f in shuffled(old, fresh, cross):
                    result[row] += a * b * f
        if sum(result.values()) != sum(states.values()) * factorial(n) * width**n:
            raise ArithmeticError("lost permutation mass")
        states = result
    return joint(states)


@cache
def one(sequence, cross):
    """Law of one pair with the same coordinates in both skills."""
    state = [1, 0, 0, 0]
    for pair in sequence:
        result = [0] * 4
        for i, w in enumerate(state):
            for j, z in enumerate(column(pair, 0, Q)):
                result[i ^ j if cross else i | j] += w * z
        state = result
    if sum(state) != Q ** len(sequence):
        raise ArithmeticError("lost path mass")
    return tuple(state)


def binomial(n, p):
    a, b = p.numerator, p.denominator - p.numerator
    for i in range(n + 1):
        yield i, comb(n, i) * a**i * b ** (n - i)


def law(name, q, method, g, d):
    seq = tuple(windows(name, q))
    cross = name == "Cross"
    row = one(seq, cross)
    pa, pb = (F(row[j] + row[3], sum(row)) for j in (1, 2))
    if method == "Joint" and g == d:
        return pa, pb, latin(seq, g, cross)
    if method == "Latin":
        a = latin(tuple((x, EMPTY) for x, _ in seq), g, cross)
        b = latin(tuple((EMPTY, y) for _, y in seq), d, cross)
        return (
            pa,
            pb,
            {(i, j): v * w for (i, _), v in a.items() for (_, j), w in b.items()},
        )
    if method not in ("Common", "IID"):
        raise ValueError("unknown design or unequal joint allocation")
    k = min(g, d) if method == "Common" else 0
    pairs = joint(counts([row] * k))
    events = Counter()
    for i, v in binomial(g - k, pa):
        for j, w in binomial(d - k, pb):
            for (a, b), mass in pairs.items():
                events[i + a, j + b] += mass * v * w
    return pa, pb, events


def evaluate(name, q, method, total, guard):
    """Integrate over terminal observations, then score the chosen skill independently."""
    t, fee = CASES[name][:2]
    if method == "Fixed":
        row = one(tuple(windows(name, q)), name == "Cross")
        pa, pb = (F(row[j] + row[3], sum(row)) for j in (1, 2))
        dash, variance = F(1 - guard), None
    else:
        g, d = guard, total - guard
        pa, pb, events = law(name, q, method, g, d)
        mass = sum(events.values())
        if any(
            sum(k[i] * w for k, w in events.items()) != p * n * mass
            for i, (n, p) in enumerate(((g, pa), (d, pb)))
        ):
            raise ArithmeticError("biased marginal")
        dash = F(sum(w for k, w in events.items() if choose(fee, g, d, *k)), mass)
        second = F(
            sum(w * (i * d - j * g) ** 2 for (i, j), w in events.items()),
            mass * (g * d) ** 2,
        )
        variance = 10000 * (second - (pa - pb) ** 2)
    gap = fee + 100 * (pa - pb)
    wrong = 1 - dash if gap > 0 else dash if gap < 0 else F(0)
    fall = (1 - dash) * pa + dash * pb
    reward = -t - fee * (1 - dash) - 100 * fall
    return (
        reward,
        wrong * abs(gap),
        wrong,
        wrong * (abs(gap) > 10),
        fall,
        dash,
        variance,
    )
