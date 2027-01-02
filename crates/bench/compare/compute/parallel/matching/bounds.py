"""Exact finite checks for the observable slope and its ratio bias."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import comb

from check import Law, dot


def span(values):
    return max(values) - min(values)


def verify(law, f):
    n = law.n
    r = law.r
    den = law.d
    target = dot(law.a, f) - dot(law.b, f)
    support = [j for j in range(len(f)) if law.a[j] + law.b[j]]
    length = span([f[j] for j in support])
    width = span([law.delta[j] for j in support])
    square = span([law.delta[j] ** 2 for j in support])
    width2 = max(
        span([law.delta[j] ** 2 for j in support if source[j]])
        for source in (law.a, law.b)
    )
    coeff = 2 * (n - 1) * length * width / n
    e = et = eq = var = cov = rem = F(0)
    conditions = defaultdict(list)
    for z, p, c, observed in law.cases:
        y = [f[i] for i in z]
        t = dot(c, y)
        s = den * t
        w = [law.delta[i] for i in z]
        pair = sum((w[i] - w[j]) * (y[i] - y[j]) for i in range(n) for j in range(i))
        assert s == 2 * pair / n
        u = s / observed
        q = observed - den
        assert abs(u) <= length and abs(t) <= n * length / den
        assert den**2 * u == den * s - s * q + u * q * q
        assert sum(abs(x * den) for x in c) <= 2 * observed
        for j in range(n):
            conditions[j, z[:j] + z[j + 1 :]].append(s)
        e += p * u
        et += p * t
        eq += p * q
        var += p * q * q
        cov += p * s * q
        rem += p * u * q * q
    assert all(span(v) <= coeff for v in conditions.values())
    assert et == target and eq == 0
    assert var <= width2**2 / (4 * n)
    assert abs(cov) <= coeff * width2 / 4
    assert abs(rem) <= length * var
    assert den**2 * (e - target) == -cov + rem
    fine = length * (2 * (n - 1) * width * width2 + width2**2) / (4 * n * den**2)
    coarse = length * (2 * (n - 1) * width * square + square**2) / (4 * n * den**2)
    universal = length * (4 * n - 3) / (4 * n * den**2)
    initial = length * (4 * n - 3) / (4 * n * (n - 1) * den)
    assert abs(e - target) <= fine <= coarse <= universal <= initial
    if r in (0, 1) or width2 == 0:
        assert e == target
    return abs(e - target), fine


def finite():
    simplex = [
        (F(x, 3), F(y, 3), F(3 - x - y, 3)) for x in range(4) for y in range(4 - x)
    ]
    count = cases = equal = separate = 0
    maxfraction = F(0)
    for a, b, m in product(simplex, simplex, (1, 2)):
        law = Law(a, b, m)
        for f in [*product((F(0), F(1)), repeat=3), (F(1, 3), F(-5, 3), F(1, 7))]:
            err, fine = verify(law, f)
            if fine:
                maxfraction = max(maxfraction, err / fine)
            count += 1
            equal += int(law.r == 0)
            separate += int(law.r == 1)
            cases += len(law.cases)
    print(
        "three-outcome trials",
        count,
        "weighted cases",
        cases,
        "equal",
        equal,
        "disjoint",
        separate,
        "largest fraction of support bound",
        maxfraction,
    )


def random_outcomes():
    # Split each public point into equally likely +/- continuations.
    # The contrast and action laws for the marginal labels do not change.
    a = (F(1, 2), F(1, 3), F(1, 6))
    b = tuple(reversed(a))
    split = lambda p: tuple(q / 2 for q in p for _ in range(2))
    y = tuple(F(j == 1) + F(t, 4) for j in range(3) for t in (-1, 1))
    for m in (1, 2):
        verify(Law(split(a), split(b), m), y)
    print("independent binary continuation noise at all three points checked")


def support():
    # Algebra on the all-exclusive ordered sample. Its probability is eps**N.
    for n, eps in product((2, 4, 16, 64), (F(1), F(1, 2), F(1, 100))):
        x = [1] * (n // 2) + [-1] * (n // 2)
        y = [F(t > 0) for t in x]
        s = 2 * dot(x, y)
        den = n - 1 + eps
        dhat = n - 1 + F(dot(x, x), n)
        assert s / dhat == 1 and s / den == n / den
        assert eps**n > 0
    # A three-to-one sample can yield a negative action weight despite the bounded ratio.
    delta = [F(-9, 10)] + [F(9, 10)] * 3
    w = F(1, 4) + (delta[0] - sum(delta) / 4) / (3 + dot(delta, delta) / 4)
    assert w == -F(53, 508)
    print("pure support extremes attained. signed individual coefficient", w)


def asymptotic():
    print("N  E[U]  N^2 bias  N^2 support bound")
    for m in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        n = 2 * m
        kcount = [0] * (n + 1)
        for i in range(m + 1):
            left = comb(m, i) * 3**i
            for j in range(m + 1):
                kcount[i + j] += left * comb(m, j)
        assert sum(kcount) == 8**m
        d = n - 1 + F(1, 15)
        eu = cov = var = rem = F(0)
        for k, num in enumerate(kcount):
            p = F(num, 8**m)
            s = F(16 * k * (n - k), 15 * n)
            dhat = n - 1 + F(1, 9) - F(16 * k, 225 * n)
            q = dhat - d
            u = s / dhat
            eu += p * u
            cov += p * s * q
            var += p * q * q
            rem += p * u * q * q
        assert cov == F(14 * n - 12, 3375 * n)
        assert var == F(56, 50625 * n)
        err = eu - F(1, 4)
        assert 0 <= rem <= var < cov
        assert -cov <= err * d * d == -cov + rem <= -cov + var < 0
        if n == 2:
            assert eu == F(30, 121)
        a, b = F(8, 15), F(16, 225)
        fine = (2 * (n - 1) * a * b + b * b) / (4 * n * d * d)
        assert abs(err) <= fine
        print(
            n,
            format(float(eu), ".12f"),
            format(float(err * n * n), ".12f"),
            format(float(fine * n * n), ".12f"),
        )
    print("limit", -F(14, 3375), float(-F(14, 3375)))


if __name__ == "__main__":
    finite()
    random_outcomes()
    support()
    asymptotic()
