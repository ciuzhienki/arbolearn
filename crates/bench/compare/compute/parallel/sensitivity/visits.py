"""Binary chance histories with exact integer path weights and shared readout rules."""

import math
from collections import defaultdict
from functools import lru_cache
from typing import NamedTuple

ADAPTIVE = ("Slope", "Mass", "Posterior", "Tracking", "Regularized")
EPS = 2**-44


class Policy(NamedTuple):
    value: float
    mass: float
    slope: float


@lru_cache(65536)
def policy(a, b, p, penalty):
    """Solve the two-action mass equation. The first slot has prior p."""
    if not (0 < p < 1 and penalty > 0 and 0 <= a <= 1 and 0 <= b <= 1):
        raise ValueError(
            "need two scores in [0,1], interior prior and positive penalty"
        )
    if a == b:
        return Policy(a, p, p)
    d = a - b
    c = penalty * (2 * p - 1)
    r = math.sqrt(penalty**2 + d * (d + 2 * c))
    return Policy(
        (a + b + r - penalty) / 2,
        2 * penalty * p / (penalty - d + r),
        (1 + (d + c) / r) / 2,
    )


def sign(x):
    return 1 if x > EPS else -1 if x < -EPS else 0


def threshold(n, m):
    u, v = math.sqrt(n * (n + 1)), math.sqrt(m * (m + 1))
    return u / (u + v)


@lru_cache(65536)
def choices(n, m, i, j, p, penalty):
    """Choose by sample counts n and m with i and j successes. A zero means a tie."""
    a, b = i / n, j / m
    row = policy(a, b, p, penalty)
    k = n + m + 1
    index = threshold(n, m)
    # Compare the first target to the fraction giving equal visit deficits.
    deficit = (n + 0.5) / k
    tracked = p / (p + (1 - p) * math.exp((b - a) * math.sqrt(8 * max(n, m))))
    if a == b:
        regularized = p
    else:
        regularized = policy(int(a > b), int(a < b), p, math.sqrt(k) / (k + 2)).mass
    return (
        sign(row.slope - index),
        sign(row.mass - index),
        sign(row.mass - deficit),
        sign(tracked - deficit),
        sign(regularized - deficit),
    )


def states(total):
    for n in range(1, total):
        for i in range(n + 1):
            for j in range(total - n + 1):
                yield n, i, j


@lru_cache(128)
def binomial(n, a):
    """Return the numerators of the outcome probabilities in units of 16 to power n."""
    return tuple(math.comb(n, i) * a**i * (16 - a) ** (n - i) for i in range(n + 1))


def fixed(total, n, a, b):
    return {
        (n, i, j): x * y
        for i, x in enumerate(binomial(n, a))
        for j, y in enumerate(binomial(total - n, b))
        if x and y
    }


def histories(a, b, p, penalty, budgets, rule, first):
    """Propagate one strategy. Total visits determine the missing second count."""
    index = ADAPTIVE.index(rule)
    law = fixed(2, 1, a, b)
    for k in range(2, max(budgets) + 1):
        if sum(law.values()) != 16**k:
            raise ArithmeticError("lost probability")
        if k in budgets:
            yield k, law
        if k == max(budgets):
            break
        new = defaultdict(int)
        for (n, i, j), weight in law.items():
            step = choices(n, k - n, i, j, p, penalty)[index]
            if step > 0 or (step == 0 and first):
                new[n + 1, i + 1, j] += a * weight
                new[n + 1, i, j] += (16 - a) * weight
            else:
                new[n, i, j + 1] += b * weight
                new[n, i, j] += (16 - b) * weight
        law = new


def floor(a, b, budget, terminal):
    """Know the probabilities while choosing visits and still report the sample estimate."""
    loss = dict(terminal)
    for k in range(budget - 1, 1, -1):
        loss = {
            (n, i, j): min(
                a * loss[n + 1, i + 1, j] + (16 - a) * loss[n + 1, i, j],
                b * loss[n, i, j + 1] + (16 - b) * loss[n, i, j],
            )
            / 16
            for n, i, j in states(k)
        }
    return math.fsum(w * loss[h] for h, w in fixed(2, 1, a, b).items()) / 256


def optimal_count(budget, x, y, first):
    """Allocate using frozen nonnegative coefficients x and y up to common scale."""
    if x + y <= 0:
        raise ValueError("empty objective")
    n = 1
    for k in range(2, budget):
        diff = sign(x / (x + y) - threshold(n, k - n))
        n += diff > 0 or (diff == 0 and first)
    return n
