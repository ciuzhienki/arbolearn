"""Two alternative recurrences for the scalar only. The draws never change."""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "gradients"
sys.path.insert(0, str(ROOT))

# isort: split
from gradient import coefficients


def balanced(row, prior, known, low, high, paid):
    """Control the difference between the terminal and continuing outcomes."""
    b = sum(prior[i] for i in known)
    d = sum(prior) - b
    a = sum(prior[i] * paid[i][0] for i in known)
    v = math.fsum(prior[i] * paid[i][0] * paid[i][1] for i in known) / a
    g = d * high + b * low
    continuation = (high - low) * d / g
    rest = [i for i in row if i not in known]
    if not rest:
        return v
    carry = []
    release = []
    last = []
    for i in rest:
        m, q = paid[i]
        r = g * (high - m) / ((a + d * high) * (high - low))
        u = v + (q - v) * (g * m / (high * (a + d * m)))
        # Constrain the paired change, never the realized estimate.
        diff = v - u
        if r and diff:
            room = (1 - r) * (1 + math.copysign(1, diff) * u)
            size = room / ((low * sum(prior) / g) * r)
            diff = math.copysign(min(abs(diff), max(size, 0.0)), diff)
        carry.append(r)
        release.append((1 - r) * u - (1 - continuation) * r * diff)
        last.append(u + diff)
    weights = coefficients(carry)
    first = math.fsum(z * a for z, a in zip(release, weights, strict=True))
    return first + math.prod(carry) * (math.fsum(last) / len(rest))


def progressive(row, prior, known, low, high, paid):
    """Integrate known hits, adding each new observation to the known set."""
    seen = set(known)
    d = sum(prior) - sum(prior[i] for i in seen)
    a = sum(prior[i] * paid[i][0] for i in seen)
    y = math.fsum(prior[i] * paid[i][0] * paid[i][1] for i in seen)
    remaining = 1.0
    estimate = 0.0
    total = sum(prior)
    for j, i in enumerate(row):
        if i in seen:
            continue
        m, score = paid[i]
        gap = a - (total - d) * low
        g = d * high + (total - d) * low
        w = g * m / (high * gap + g * m)
        u = w * score + (1 - w) * (y / a)
        if j + 1 == len(row):
            return estimate + remaining * u
        r = g * (high - m) / ((a + d * high) * (high - low))
        estimate += remaining * (1 - r) * u
        remaining *= r
        if not remaining:
            return estimate
        seen.add(i)
        d -= prior[i]
        a += prior[i] * m
        y += prior[i] * m * score
    return estimate + remaining * (y / a)


def mirror(row, *args):
    """Integrate all rotations and reflections within a single list."""
    return math.fsum(
        progressive(seq[j:] + seq[:j], *args)
        for seq in (row, row[::-1])
        for j in range(len(seq))
    ) / (2 * len(row))


def fold(method, prior, low, high, lists, paid):
    if not (0 < low < high and len(lists) >= 2 and all(lists)):
        raise ValueError("strict bounds and independent nonempty lists required")
    if any(p <= 0 for p in prior):
        raise ValueError("positive prior")
    for row in lists:
        for i in row:
            if not 0 <= i < len(prior):
                raise ValueError("invalid label")
            m, q = paid[i]
            if not low <= m <= high or not -1 <= q <= 1:
                raise ValueError("invalid reply")
    values = []
    for h, row in enumerate(lists):
        known = set().union(*(part for j, part in enumerate(lists) if j != h))
        values.append(method(row, prior, known, low, high, paid))
    return math.fsum(values) / len(values)
