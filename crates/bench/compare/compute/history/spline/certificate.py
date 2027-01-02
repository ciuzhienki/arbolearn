"""Secondary exact arithmetic. Compare two formulas in T without new histories."""

from fractions import Fraction as F
from math import comb

from screen import LAWS


def inner(a, b):
    if a is None and b is None:
        return F(1)
    if a is None or b is None:
        return (1 - (b if a is None else a)) ** 2 / 2
    z = max(a, b)
    return (1 - z**3) / 3 - (a + b) * (1 - z**2) / 2 + a * b * (1 - z)


def square_projection(basis, moments):
    # Solve in the original hinge basis, independently of the fit with three diagonals.
    rows = [
        [inner(x, y) for y in basis] + [v] for x, v in zip(basis, moments, strict=True)
    ]
    for i in range(len(rows)):
        pivot = rows[i][i]
        rows[i] = [x / pivot for x in rows[i]]
        for j in range(len(rows)):
            if j != i:
                rows[j] = [
                    a - rows[j][i] * b for a, b in zip(rows[j], rows[i], strict=True)
                ]
    return sum(v * row[-1] for row, v in zip(rows, moments, strict=True))


def certificate(name, h):
    caps, masses = LAWS[name]
    law = [(F(a, 12), F(m, sum(masses))) for a, m in zip(caps, masses, strict=True)]
    xlo, xhi = law[0][0], law[-1][0]
    basis = [None] + [F(i, h) for i in range(h)]
    mean = [sum(p * inner(a, x) for a, p in law) for x in basis]
    fit = square_projection(basis, mean)
    norm = sum(p * q * inner(a, b) for a, p in law for b, q in law)
    projected = sum(
        p * square_projection(basis, [inner(a, x) for x in basis]) for a, p in law
    )
    bias = (norm - fit) / 8
    drift = (projected - fit) / (8 * h)
    raw = (sum(p * inner(a, a) for a, p in law) - norm) / (8 * h)
    variance = sum(p * a * a for a, p in law) - sum(p * a for a, p in law) ** 2
    total = 0
    for rank in range(1, h + 1):
        mean = second = previous = cumulative = F(0)
        for x, p in law:
            cumulative += p
            cdf = sum(
                comb(h, i) * cumulative**i * (1 - cumulative) ** (h - i)
                for i in range(rank, h + 1)
            )
            mean += x * (cdf - previous)
            second += x * x * (cdf - previous)
            previous = cdf
        total += second - mean**2
    a = (total / (2 * h)) ** 2 / (xhi - xlo) if xhi > xlo else F(0)
    d = (1 - xhi) * variance / h
    assert d >= 2 * a
    return bias, drift, raw, a, d


def calculate(name, h):
    bias, drift, raw, a, d = certificate(name, h)

    def difference(t):
        return (a - 8 * bias) * t**2 + (d - 2 * a - 8 * drift) * t + a

    crossing = None
    if a > 8 * bias:
        # First integer above the rightmost root.
        crossing = 1
        while difference(crossing) <= 0 or difference(crossing + 1) <= difference(
            crossing
        ):
            crossing += 1
    return name, h, bias, drift, raw, a, d, crossing, (raw - drift) / bias
