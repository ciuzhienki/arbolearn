"""Reconcile the six-position substitution with the actual joint distribution."""
# usage: python3 -BS moments.py

from collections import Counter
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from math import factorial, prod

from certificate.direct import expression
from joint import closed


def compare(counts, r, t):
    labels = range(len(t))
    u = [F(c, sum(counts)) for c in counts]
    v = [p * a for p, a in zip(u, t, strict=True)]
    m = sum(v)
    h = sum(max(p * r, q) for p, q in zip(u, v, strict=True))
    teacher = [w / m for w in v]
    joint = closed((counts, 2, 1, max(r, *t), (r,) * len(t), t))

    def w(i, j):
        return F(abs(t[i] - t[j]), t[i] + t[j])

    def distance(p, q):
        return sum(p[i] * q[j] * w(i, j) ** 2 for i, j in product(labels, repeat=2))

    def triangle(p, q):
        return sum(
            u[i] * p[j] * q[k] * (w(i, j) * w(i, k) * w(j, k)) ** 2
            for i, j, k in product(labels, repeat=3)
        )

    cross = sum(
        p * q * w(i, l) * w(k, j)
        for ((i, j), p), ((k, l), q) in product(joint.items(), repeat=2)
    )
    b = distance(u, teacher)
    prior = 57 * b - 24 * distance(u, u) - 6 * distance(teacher, teacher)
    prior += 8 * triangle(u, teacher) + 4 * triangle(teacher, teacher) - 27 * cross
    main = extra = 0
    for indices in combinations_with_replacement(labels, 6):
        p = prod(u[i] for i in indices) / prod(
            factorial(j) for j in Counter(indices).values()
        )
        a, e = expression(tuple(t[i] for i in indices), r)
        main += a * p
        extra += e * p
    return (main, extra), ((m * h) ** 2 * prior, (m * h * b) ** 2 * F(27, 8))


if __name__ == "__main__":
    for r in (1, 3, 4, 12):
        actual, expected = compare((1, 2, 3), r, (2, 4, 9))
        if actual != expected:
            raise ArithmeticError((r, actual, expected))
        print(r, *actual)
