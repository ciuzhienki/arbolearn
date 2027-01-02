"""Simultaneous one-sided failure limits and paired percentile intervals."""

import math
import random
from fractions import Fraction
from functools import cache
from heapq import heappush, heapreplace

TESTS = 24
LABELS = 256
DRAWS = 65_536
RANK = 68
SEED = 453611

# An independent draw can hit a public or reserved validation label, or
# repeat an earlier draw. All tests share this one possible coupling failure.
COUPLING = Fraction(LABELS * (32 + 2048) + math.comb(LABELS, 2), 1 << 64)
ALPHA = (Fraction(1, 20) - COUPLING) / TESTS
_CHOOSE = tuple(math.comb(LABELS, i) for i in range(LABELS + 1))


def _below(p, failures):
    """Compare the binomial lower tail at p with ALPHA using only integers."""
    a, d = p.as_integer_ratio()
    b = d - a
    # Build sum_i C(n,i) a^i b^(failures-i) and restore the common power.
    power = total = 1
    for i in range(1, failures + 1):
        power *= a
        total = total * b + _CHOOSE[i] * power
    return total * b ** (LABELS - failures) * ALPHA.denominator <= (
        d**LABELS * ALPHA.numerator
    )


@cache
def limits(failures: int) -> float:
    """Round the exact one-sided Clopper-Pearson endpoint upward to binary64."""
    if type(failures) is not int or not 0 <= failures <= LABELS:
        raise ValueError("expected a failure count from 0 through 256")
    if failures == LABELS:
        return 1.0
    # The tail decreases strictly. Stop at adjacent floats to bound the
    # rounding error by their spacing, including near a power of two.
    lo, hi = 0.0, 1.0
    while math.nextafter(lo, hi) != hi:
        mid = (lo + hi) * 0.5
        if _below(mid, failures):
            hi = mid
        else:
            lo = mid
    return hi


def _pack(series):
    """Pack one integer per label so adding it selects that label for every test."""
    packed = [0] * LABELS
    fields = []
    shift = 0
    for row in series:
        if len(row) != LABELS or any(
            type(x) not in (int, float) or not math.isfinite(x) for x in row
        ):
            raise ValueError("expected 256 finite differences in label order")
        # Binary64 denominators are powers of two. In each test subtract
        # its minimum in exact units, then reserve enough bits even if
        # every sampled index selects its maximum. Fields cannot carry.
        ratios = [x.as_integer_ratio() for x in row]
        scale = max(d for _, d in ratios)
        units = [a * (scale // d) for a, d in ratios]
        base = min(units)
        width = (LABELS * (max(units) - base)).bit_length()
        for i, value in enumerate(units):
            packed[i] |= (value - base) << shift
        fields.append((shift, (1 << width) - 1, LABELS * base, LABELS * scale))
        shift += width
    return packed, fields


def intervals(series: list[list[float]]) -> list[tuple[float, float]]:
    """Use one common stream for 24 rows of 256 paired six-setting averages.

    Rank exact sums of the supplied values, then round each selected mean
    once to binary64. This excludes any earlier error in forming the inputs.
    Sampling coverage of the percentile intervals remains approximate.
    """
    if len(series) != TESTS:
        raise ValueError("expected all 24 paired comparisons")
    packed, fields = _pack(series)
    bits = random.Random(SEED).getrandbits
    tails = [([], []) for _ in fields]
    for i in range(DRAWS):
        total = sum(packed[bits(8)] for _ in range(LABELS))
        for (shift, mask, _, _), (low, high) in zip(fields, tails, strict=True):
            value = (total >> shift) & mask
            # Retain the 68 smallest (negated) and largest, counting ties.
            if i < RANK:
                heappush(low, -value)
                heappush(high, value)
            else:
                if value < -low[0]:
                    heapreplace(low, -value)
                if value > high[0]:
                    heapreplace(high, value)
    return [
        ((base - low[0]) / divisor, (base + high[0]) / divisor)
        for (_, _, base, divisor), (low, high) in zip(fields, tails, strict=True)
    ]
