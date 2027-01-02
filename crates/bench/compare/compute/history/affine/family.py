"""One-safe, two-risky payoff vectors. The observation unit is a complete menu."""

from fractions import Fraction
from math import exp, expm1, fsum, isfinite, log1p
from struct import pack, unpack

DELTA = Fraction(1, 32)
STEP = Fraction(3, 8)
LOWER = Fraction(2573, 1_000_000)
UPPER = Fraction(2575, 1_000_000)
BARRIER = LOWER - Fraction(1, 1_000_000)
TINY = 2.0**-20
EVENTS = ((-1, -1, 0), (-1, 1, 0), (1, -1, 0), (1, 1, 0))


def event_masses(delta, shared=0):
    """Mix independent draws with a common draw without changing either marginal."""
    if not -1 <= delta <= 1 or not 0 <= shared <= 1:
        raise ValueError("probability range")
    fail = (1 + delta) / 2
    win = 1 - fail
    different = (1 - shared) * fail * win
    return fail - different, different, different, win - different


def affine(row, span):
    """Use a positive common bound on within-menu ranges. Never fit it to a draw."""
    if not row or not all(isfinite(x) for x in row):
        raise ValueError("empty or invalid row")
    if not isfinite(span) or span <= 0 or max(row) - min(row) > span:
        raise ValueError("span")
    k = len(row)
    mid = sum(row, Fraction()) / k
    return tuple((1 + (v - mid) / span) / k for v in row)


def soft(row, beta):
    """Direct reference before pooling."""
    best = max(row)
    weights = [exp(beta * (x - best)) for x in row]
    return tuple(w / fsum(weights) for w in weights)


def amplified(row):
    """Subtract the uniform policy before increasing a small softmax signal."""
    k = len(row)
    weights = [expm1(TINY * x) for x in row]
    total = fsum(weights)
    return tuple(1 / k + (x - total / k) / ((k + total) * 2 * TINY) for x in weights)


def f32(x):
    return unpack("f", pack("f", x))[0]


def margin(labels):
    """Normalize after adding the labels, including any rounding in their mass."""
    x, y, safe = labels
    return (2 * safe - x - y) / (2 * (x + y + safe))


def soft_margin(d, r, z):
    """Mean safe mass minus mean individual risky mass. z = tanh(beta / 2)."""
    return 6 * d * z / (9 - z * z) - 2 * z * z * (12 * r - 3 - z * z) / (
        (9 - z * z) * (3 + z * z)
    )


def ceiling(d, r):
    """For r > 1/3, bound the margin for every nonnegative inverse temperature."""
    if r <= Fraction(1, 3):
        return 1
    return min(1, 9 * max(0, d) ** 2 / (16 * (3 * r - 1)))


def threshold(step):
    """Cross-entropy threshold. Zero denotes the limit as the two codes merge."""
    if step == 0:
        return 0.0
    if not 0 < step <= Fraction(1, 2):
        raise ValueError("step")
    gap = log1p(expm1(step) / 3) - log1p(expm1(-step) / 3)
    return (3 * gap / (2 * step) - 1) / 2
