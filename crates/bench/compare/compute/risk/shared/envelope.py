"""Rational return bounds on Bridge. All internal values are positive costs."""

import heapq
from fractions import Fraction as Q
from functools import cache
from itertools import pairwise, product
from math import comb, factorial

GOAL, START, LIMIT, FINE = 18, 15, 64, 99
POLICIES = tuple("".join(a) for a in product("SF", repeat=GOAL - START))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@cache
def bins(degree):
    return tuple(comb(degree, i) for i in range(degree + 1))


@cache
def area(degree):
    return tuple(factorial(i) * factorial(degree - i) for i in range(degree + 1))


def mass(row):
    return sum(a * b for a, b in zip(row, area(len(row) - 1), strict=True))


def elevate(row, degree):
    """Multiply by (1-x+x) until the unnormalized Bernstein degrees agree."""
    gap = degree + 1 - len(row)
    if gap == 0:
        return row
    if gap == 1:
        return (row[0], *(a + b for a, b in pairwise(row)), row[-1])
    if len(row) == 1:
        return tuple(row[0] * v for v in bins(degree))
    require(gap > 0, "negative elevation")
    result = [0] * (degree + 1)
    for i, a in enumerate(row):
        for j, b in enumerate(bins(gap)):
            result[i + j] += a * b
    return tuple(result)


def shift(row, constant, scale=1):
    return tuple(
        a * scale + constant * m for a, m in zip(row, bins(len(row) - 1), strict=True)
    )


def choose(slow, fast, mode, position):
    if mode == "lower":
        return tuple(map(min, slow, fast))
    if mode == "feasible":
        return slow if mass(slow) <= mass(fast) else fast
    return fast if mode[position] == "F" else slow


def solve(a, b, den, mode):
    """Map x in [0,1] to p=(a+(b-a)x)/den. Costs have a common integer scale per tick."""
    require(0 <= a <= b <= den and den > 0, "probability interval")
    require(mode in (*POLICIES, "lower", "feasible"), "policy")
    unit = 3 * den
    history = [[(0,)] * (GOAL - START + 1)]
    scale = 1
    for t in range(1, LIMIT - START + 1):
        prefix = min(t - 1, START)
        reset = shift(history[t - 1 - prefix][0], (FINE + prefix) * scale, unit**prefix)
        state = []
        prev = history[-1]
        for pos, (same, next_state) in enumerate(pairwise(prev)):
            degree = max(len(same) - 1, len(next_state), len(reset))
            stay = elevate(same, degree)
            progress = elevate(next_state, degree)
            slow = tuple(den * (2 * x + y) for x, y in zip(stay, progress, strict=True))
            fall = elevate(reset, degree - 1)
            success = elevate(next_state, degree - 1)
            fast = [0] * (degree + 1)
            for i, (x, y) in enumerate(zip(fall, success, strict=True)):
                fast[i] += 3 * (a * x + (den - a) * y)
                fast[i + 1] += 3 * (b * x + (den - b) * y)
            action = choose(slow, fast, mode, pos)
            state.append(shift(action, scale * unit))
        history.append([*state, (0,)])
        scale *= unit
    row = shift(history[-1][0], START * scale)
    require(len(row) == 10, "unexpected exposure degree")
    return row, scale


def to_powers(row):
    """Expand sum r_i x^i (1-x)^(d-i) in ascending powers of x."""
    power = [0] * len(row)
    for i, c in enumerate(row):
        for j, m in enumerate(bins(len(row) - 1 - i)):
            power[i + j] += (-1) ** j * c * m
    return tuple(power)


@cache
def costs(policy):
    coef, scale = solve(0, 1, 1, policy)
    return tuple(Q(v, scale) for v in to_powers(coef))


@cache
def falls(policy):
    """First fall only. Earlier slow moves must finish before each exposed fast step."""
    count = 0
    out = [Q(0)] * 4
    for index, command in enumerate(policy):
        if command == "F":
            time = LIMIT - START - 1 - count
            need = index - count
            chance = 1 - Q(
                sum(comb(time, k) * 2 ** (time - k) for k in range(need)), 3**time
            )
            for j, m in enumerate(bins(count)):
                out[j + 1] += (-1) ** j * m * chance
            count += 1
    return tuple(out)


def average(row, scale):
    return Q(mass(row), scale * factorial(len(row)))


def bound(a, b, den, timed):
    if timed:
        return tuple(average(*solve(a, b, den, mode)) for mode in ("lower", "feasible"))
    rows = [solve(a, b, den, policy) for policy in POLICIES]
    scale = rows[0][1]
    lower = tuple(map(min, zip(*(v for v, _ in rows), strict=True)))
    return average(lower, scale), min(average(*r) for r in rows)


@cache
def rare_oracle(timed, tolerance=Q(1, 10**7)):
    """Enclose the uniform mean of the minimum cost at each hazard on [1/500, 1/50]."""
    require(tolerance > 0, "positive tolerance")
    pieces = []
    low = high = Q(0)

    def add(a, b, den):
        nonlocal low, high
        left, right = bound(a, b, den, timed)
        require(left <= right, "reversed envelope")
        weight = Q((b - a) * 500, 9 * den)
        lo, hi = left * weight, right * weight
        heapq.heappush(pieces, (lo - hi, a, b, den, lo, hi))
        low += lo
        high += hi

    add(1, 10, 500)
    while high - low > tolerance:
        _, a, b, den, lo, hi = heapq.heappop(pieces)
        low -= lo
        high -= hi
        add(2 * a, a + b, 2 * den)
        add(a + b, 2 * b, 2 * den)
    return low, high, len(pieces)
