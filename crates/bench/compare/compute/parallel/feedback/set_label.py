"""Conditional one-list corrections on an unordered set. Exact small-menu reference."""

from fractions import Fraction as F

from one import prepare


def sum_subsets(p, s, m, observed):
    """Return the probability and numerator for exactly the observed keys.

    The alternating sum can suffer severe cancellation. Use exact fractions.
    The input may include keys whose correction vanishes identically.
    """
    keys = tuple(observed)
    n = len(keys)
    v = 1 - s
    b = F(0)
    dm = dx = F(1)
    h = dict.fromkeys(keys, F(0))
    k = h.copy()
    total = h.copy()
    prob = F(0)
    sign = (-1) ** n
    active = set()
    # The Gray code changes one membership at a time. Apply that change
    # to the two sums of edge increments before evaluating the subset.
    for step in range(1, 1 << n):
        i = keys[(step & -step).bit_length() - 1]
        sign = -sign
        change = -1 if i in active else 1
        if change < 0:
            active.remove(i)
        b += change * p[i]
        dm -= change * v * p[i] * (1 - m[i])
        dx -= change * p[i] * (1 - observed[i])
        for j in active:
            left = observed[i] * m[j]
            right = observed[j] * m[i]
            delta = change * p[i] * p[j] * (left - right)
            flux = delta * (m[i] + m[j]) / (left + right)
            h[i] += flux
            h[j] -= flux
            k[i] += delta
            k[j] -= delta
        if change > 0:
            active.add(i)
        g = 1 - v * b
        prob += sign * s * b / g
        factor = sign * v * s / (dm * g * dx)
        for j in active:
            total[j] += factor * ((1 - b) * h[j] + b * k[j])
    return prob, total


def label(p, s, m, observed):
    """Return set probability and the unbiased, possibly signed label on that set."""
    p, m, s = tuple(map(F, p)), tuple(map(F, m)), F(s)
    seen = {i: F(x) for i, x in observed.items()}
    u, q = prepare(p, s, m)
    if not seen or any(
        type(i) is not int or i not in range(len(p)) or not s <= x <= 1
        for i, x in seen.items()
    ):
        raise ValueError("expected a nonempty observed set and feasible scores")
    prob, correction = sum_subsets(p, s, m, seen)
    for i, mass in correction.items():
        u[i] += mass / (q * prob)
    return prob, tuple(u)
