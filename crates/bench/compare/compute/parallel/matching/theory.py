"""Exact conditional estimates for two actions with equal, fixed quotas."""

from fractions import Fraction as F
from itertools import permutations
from math import isqrt, prod
from typing import NamedTuple


class Record(NamedTuple):
    """Two likelihoods and returns. Use zero for an impossible source's return."""

    a: F
    b: F
    x: F
    y: F


def _quota(rows):
    if not rows or len(rows) % 2:
        raise ValueError("need a positive even count")
    for row in rows:
        if any(type(value) not in (F, int) for value in row):
            raise ValueError("need exact rational inputs")
        if row.a < 0 or row.b < 0 or not (row.a or row.b):
            raise ValueError("invalid likelihoods")
    return len(rows) // 2


def direct(rows):
    """A generated the first half, B the second."""
    m = _quota(rows)
    if any(not r.a for r in rows[:m]) or any(not r.b for r in rows[m:]):
        raise ValueError("impossible observed assignment")
    return F(sum(r.x for r in rows[:m]), m), F(sum(r.y for r in rows[m:]), m)


def permuted(rows):
    """Independent oracle. Assign all records to all slots, including copies."""
    m = _quota(rows)
    if m > 3:
        raise ValueError("the factorial check only covers up to six rows")
    total = x = y = F(0)
    for order in permutations(rows):
        left, right = order[:m], order[m:]
        probability = prod(r.a for r in left) * prod(r.b for r in right)
        total += probability
        x += probability * sum(r.x for r in left)
        y += probability * sum(r.y for r in right)
    if not total:
        raise ValueError("no possible assignment")
    return x / (m * total), y / (m * total)


def all_scores(rows):
    """Track the total weight and weighted sums at each possible count of A."""
    m = _quota(rows)
    c, x, y = ([F(0)] * (m + 1) for _ in range(3))
    c[0] = F(1)
    for n, row in enumerate(rows, start=1):
        a, b, u, v = row
        for k in range(min(n, m), -1, -1):
            # Descend so both k and k-1 still describe the previous prefix.
            y[k] = b * (y[k] + c[k] * v)
            x[k] *= b
            c[k] *= b
            if k:
                y[k] += a * y[k - 1]
                x[k] += a * (x[k - 1] + c[k - 1] * u)
                c[k] += a * c[k - 1]
    if not c[m]:
        raise ValueError("no possible assignment")
    return x[m] / (m * c[m]), y[m] / (m * c[m])


def paired(rows):
    """Pair i with i + m. A feasible total count can still violate a pair."""
    m = _quota(rows)
    x = y = F(0)
    for u, v in zip(rows[:m], rows[m:], strict=True):
        keep, swap = u.a * v.b, v.a * u.b
        if not (keep or swap):
            raise ValueError("no possible assignment in pair")
        p = F(keep, keep + swap)
        x += p * u.x + (1 - p) * v.x
        y += p * v.y + (1 - p) * u.y
    return x / m, y / m


def balance(rows, *, center=0, normalize=False):
    """Use a fixed center. Normalizing or fitting it on these draws can add bias."""
    m = _quota(rows)
    if type(center) not in (F, int):
        raise ValueError("need an exact center")
    x = y = mass = F(0)
    for row in rows:
        w = F(row.a, row.a + row.b)
        x += w * (row.x - center)
        y += (1 - w) * (row.y - center)
        mass += w
    if normalize and mass in (0, 2 * m):
        raise ValueError("cannot normalize an empty row")
    if sum(r.a > 0 for r in rows) < m or sum(r.b > 0 for r in rows) < m:
        raise ValueError("no possible assignment")
    return center + x / (mass if normalize else m), center + y / (
        2 * m - mass if normalize else m
    )


def raw_bounds(scores, penalty):
    """Bound the raw expectation for equal priors. Zero selects the maximum."""
    x, y = scores
    if any(type(v) not in (F, int) for v in (x, y, penalty)) or penalty < 0:
        raise ValueError("need rational scores and a nonnegative penalty")
    if penalty == 0:
        return max(scores), max(scores)
    square = penalty**2 + (x - y) ** 2
    scale = 2**32
    floor = F(isqrt(square * scale**2 // 1), scale)
    ceil = floor if floor**2 == square else floor + F(1, scale)
    shift = x + y - penalty
    return (shift + floor) / 2, (shift + ceil) / 2
