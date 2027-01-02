"""Exact rational checks on a fixed symmetric pair. No fitted scores or sampled menus."""

from fractions import Fraction
from math import comb, floor

from family import BARRIER, DELTA, LOWER, STEP, UPPER


def interval(x):
    """Bound exp(x) with a positive Taylor series and a geometric remainder."""
    if not 0 < x < 1:
        raise ValueError("small positive arguments")
    partial = term = Fraction(1)
    for j in range(1, 13):
        term = term * x / j
        partial += term
    return partial, partial + term * x / 13 / (1 - x / 14)


def bound_threshold(step=STEP, lower=LOWER, upper=UPPER):
    """Compare exp(4 step (theta + 1/2)/3) with the ratio of normalizers."""
    lo, hi = interval(step)
    test_lo = interval(4 * step * (lower + Fraction(1, 2)) / 3)[1]
    test_hi = interval(4 * step * (upper + Fraction(1, 2)) / 3)[0]
    if test_lo * (2 * hi + 1) >= lo * (lo + 2) or test_hi * (2 * lo + 1) <= hi * (
        hi + 2
    ):
        raise ArithmeticError("threshold interval")


def exact(n):
    """Integer probability counts. The only divisions below are exact or rational."""
    if n < 1:
        raise ValueError("sample size")
    total = 64 ** (2 * n)
    if DELTA != Fraction(1, 32) or STEP != Fraction(3, 8):
        raise ValueError("unverified law or codes")
    if not 0 < BARRIER < LOWER:
        raise ArithmeticError("margin barrier")
    bound_threshold()
    if floor(n * 6 * LOWER) != floor(n * 6 * UPPER):
        raise ArithmeticError("threshold interval spans a count")

    def difference(cutoff):
        return sum(
            comb(2 * n, n + t)
            * (33 ** (n + t) * 31 ** (n - t) - 31 ** (n + t) * 33 ** (n - t))
            for t in range(cutoff + 1, n + 1)
        )

    # Count only histories on which softmax cannot choose the positive code.
    missed = 0
    for mixed in range(n // 3 + 1, n + 1):
        remaining = n - mixed
        right = 16 * n * (3 * mixed - n) * BARRIER.numerator
        choose = comb(n, mixed) * (2 * 33 * 31) ** mixed
        partial = 0
        for t in range(1 + (remaining % 2 == 0), remaining + 1, 2):
            # Check the defining inequality directly, without the other sum's root.
            if 9 * t * t * BARRIER.denominator > right:
                break
            a = (remaining + t) // 2
            b = remaining - a
            partial += (
                comb(remaining, a)
                * (33 * 31) ** (2 * b)
                * (33 ** (2 * t) - 31 ** (2 * t))
            )
        missed += choose * partial

    best = difference(0)
    linear = difference(floor(n * 6 * LOWER))
    return {
        "mean": Fraction(total + best, 2 * total),
        "affine": Fraction(total + linear, 2 * total),
        "soft_upper": Fraction(total + best - missed, 2 * total),
    }


if __name__ == "__main__":
    print("menus\tmean\taffine\tsoft_upper\tgain_floor")
    for size in (1, 8, 32, 128, 512, 1024):
        result = exact(size)
        floor_gain = DELTA * (result["affine"] - result["soft_upper"])
        print(
            size,
            *(f"{float(x):.10f}" for x in (*result.values(), floor_gain)),
            sep="\t",
        )
