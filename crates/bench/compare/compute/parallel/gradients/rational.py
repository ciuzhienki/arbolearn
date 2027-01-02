"""Exact rational reference for signed policy and value estimates on fixed lists."""

from collections import Counter
from fractions import Fraction as F


def _paid(low, high, rows, answers, size=None):
    if type(low) is not int or type(high) is not int or not 0 < low < high:
        raise ValueError("expected positive, strictly ordered integer bounds")
    paid = {}
    for row in rows:
        if not row:
            raise ValueError("a list needs its final ticket")
        for i in row:
            if type(i) is not int or i < 0 or (size is not None and i >= size):
                raise ValueError("invalid ticket")
            if i not in paid:
                m, q = answers[i]
                if type(m) is not int or not low <= m <= high:
                    raise ValueError("expected a bounded integer factor")
                if type(q) not in (int, F):
                    raise ValueError("expected an integer or rational return")
                paid[i] = m, m * F(q)
    return paid


def winner(low, high, row, answers):
    """Positive masses of the winner conditional on one ordered list."""
    row = tuple(row)
    paid = _paid(low, high, (row,), answers)
    law = {row[-1]: F(1)}
    for i in reversed(row[:-1]):
        hit = F(paid[i][0] - low, high - low)
        if hit:
            law = {j: (1 - hit) * w for j, w in law.items() if hit < 1}
            law[i] = law.get(i, 0) + hit
    return law


def _areas(low, high, row, paid):
    counts = Counter(row)
    if all(paid[i][0] in (low, high) for i in counts):
        # Only powers of (1 - u) remain. Long endpoint lists stay small.
        hits = sum(n for i, n in counts.items() if paid[i][0] == high)
        for i, n in counts.items():
            yield i, F(n, hits + (paid[i][0] == low))
        return
    # Integer coefficients of the product of (1 - gap * t), t = u / (high - low).
    poly = [1]
    for i in row:
        gap = paid[i][0] - low
        if gap:
            poly.append(0)
            for d in range(len(poly) - 1, 0, -1):
                poly[d] -= gap * poly[d - 1]
    for i, count in counts.items():
        # Divide out one occurrence and integrate the quotient term by term.
        gap = paid[i][0] - low
        area, coefficient, scale = F(0), 0, 1
        for d, a in enumerate(poly):
            coefficient = a + gap * coefficient
            area += F(coefficient, scale * (d + 1))
            scale *= high - low
        yield i, count * area


def _fold(prior, low, high, row, seen, paid):
    # Impute the two unnormalized moments (factor, factor times return).
    c = F(sum(paid[i][0] for i in seen), len(seen))
    d = sum(paid[i][1] for i in seen) / len(seen)
    masses, reward = [], F(0)
    for i, p in enumerate(prior):
        m, mq = paid[i] if i in seen else (c, d)
        masses.append(p * m)
        reward += p * mq
    z = sum(masses)
    delta = [F(0)] * (len(prior) + 1)
    for i, area in _areas(low, high, row, paid):
        if i not in seen:
            m, mq = paid[i]
            delta[i] = area * (m - c) / high
            delta[-1] += area * (mq - d) / high
    scale = (F(1) - sum(delta[:-1])) / z
    return tuple(scale * a + b for a, b in zip((*masses, reward), delta, strict=True))


def estimate(prior, low, high, lists, answers):
    """Return rational signed coordinates and a scalar from (factor, raw return) pairs.

    Only labels in the lists need answers. Each factor excludes the integer prior.
    The caller supplies at least two independently drawn lists for unbiased means.
    """
    prior, rows = tuple(prior), tuple(map(tuple, lists))
    if not prior or any(type(p) is not int or p <= 0 for p in prior):
        raise ValueError("expected positive integer priors")
    if len(rows) < 2:
        raise ValueError("cross-fitting needs at least two lists")
    paid = _paid(low, high, rows, answers, len(prior))
    folds = []
    for k, row in enumerate(rows):
        seen = set().union(*rows[:k], *rows[k + 1 :])
        folds.append(_fold(prior, low, high, row, seen, paid))
    *policy, value = (sum(col) / len(rows) for col in zip(*folds, strict=True))
    return tuple(policy), value
