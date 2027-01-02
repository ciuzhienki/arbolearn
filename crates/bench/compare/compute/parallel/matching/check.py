"""Finite checks for centered action contrasts. Python standard library only."""

from fractions import Fraction as F
from itertools import product
from math import prod


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


class Law:
    def __init__(self, a, b, m):
        assert sum(a) == sum(b) == 1
        self.a, self.b, self.m = a, b, m
        self.n = n = 2 * m
        self.delta = tuple((x - y) / (x + y) if x + y else F(0) for x, y in zip(a, b))
        self.r = r = dot(a, self.delta)
        assert dot(b, self.delta) == -r
        self.d = n - 1 + r
        self.cases = []
        for z in product(range(len(a)), repeat=n):
            p = prod(a[i] for i in z[:m]) * prod(b[i] for i in z[m:])
            if not p:
                continue
            w = [self.delta[i] for i in z]
            x = [u - sum(w) / n for u in w]
            c = [2 * u / self.d for u in x]
            assert sum(c) == 0
            self.cases.append((z, p, c, n - 1 + dot(w, w) / n))
        assert sum(w for _, w, _, _ in self.cases) == 1

    def test(self, f, cut):
        target = dot(self.a, f) - dot(self.b, f)
        s, t, dhat, num, energy = map(F, [0] * 5)
        for z, p, c, d in self.cases:
            value = dot(c, [f[i] for i in z])
            t += p * value
            s += p * value * self.d
            dhat += p * d
            num += p * (value * self.d - cut * d)
            energy += p * dot(c, c)
        assert t == target and s == self.d * target and dhat == self.d
        assert num == self.d * (target - cut) and energy == 4 * self.r / self.d


def basis(n):
    return [tuple(F(i == j) for i in range(n)) for j in range(n)]


def verify():
    simplex = [
        (F(x, 3), F(y, 3), F(3 - x - y, 3)) for x in range(4) for y in range(4 - x)
    ]
    laws = cases = 0
    for a, b, m in product(simplex, simplex, (1, 2)):
        L = Law(a, b, m)
        for f in basis(3):
            L.test(f, F(7, 11))
        cases += len(L.cases)
        laws += 1
    print(
        "designs",
        laws,
        "ordered record cases",
        cases,
        "three basis functions per design",
    )


def ratio():
    law = Law((F(3, 4), F(1, 4)), (F(1, 2), F(1, 2)), 1)
    coupled = {(0, 0): F(1, 2), (0, 1): F(1, 4), (1, 1): F(1, 4)}
    shared = ratio = adaptive = selected = pr = positive = F(0)
    for z, p, c, d in law.cases:
        t = dot(c, [F(i == 0) for i in z])
        s = t * law.d
        shared += coupled.get(z, 0) * t
        ratio += p * s / d
        if s > d / 4:
            selected += p * t
            pr += p
        positive += p * max(0, s - d / 4)
        adaptive += p * (s - t * d)
    assert shared == F(1, 8) and ratio - F(1, 4) == -F(1, 484)
    assert (ratio, adaptive, selected / pr, positive) == (
        F(30, 121),
        F(-1, 450),
        F(1, 2),
        F(119, 900),
    )
    print(
        "ratio, same-sample threshold, selected mean, positive-part",
        ratio,
        adaptive,
        selected / pr,
        positive,
    )


def triangle():
    law = Law((F(1, 2), F(1, 3), F(1, 6)), (F(1, 6), F(1, 3), F(1, 2)), 1)
    for i, f in enumerate(basis(3)):
        et = ea = es = vt = va = nt = na = het = hea = dist = F(0)
        for z, p, c, d in law.cases:
            g = [
                F(6, 5) * ((j == 0) - (j == 2)) if set(z) == {0, 2} else F(0) for j in z
            ]
            y = [f[j] for j in z]
            t = dot(c, y)
            a = dot(g, y)
            et += p * t
            ea += p * a
            vt += p * t * t
            va += p * a * a
            es += p * (t if dot(c, c) < dot(g, g) else a)
            nt += p * dot(c, c)
            na += p * dot(g, g)
            dist += p * sum((u - v) ** 2 for u, v in zip(c, g))
            het += p * sum(u * u * (1 if j == 1 else F(1, 16)) for u, j in zip(c, z))
            hea += p * sum(u * u * (1 if j == 1 else F(1, 16)) for u, j in zip(g, z))
        assert et == ea == law.a[i] - law.b[i]
        assert dist == na - nt == F(8, 35)
        assert (het, hea) == (F(11, 98), F(1, 20))
        if i == 0:
            assert es == F(5, 21) and et == F(1, 3)
            print("post-selection and truth", es, et)
        if i == 1:
            tvar = vt - et**2 + nt / 16
            avar = va - ea**2 + na / 16
            assert (tvar, avar) == (F(23, 196), F(1, 20))
            print(
                "noise weights",
                nt,
                na,
                "total variances",
                tvar,
                avar,
                "heterogeneous noise",
                het,
                hea,
            )


def signs():
    law = Law((F(1, 2), F(0), F(1, 2)), (F(0), F(1, 2), F(1, 2)), 1)
    (c,) = [c for z, p, c, d in law.cases if z == (0, 1)]
    assert c == [F(4, 3), -F(4, 3)]
    print("signed slope on separated outcomes", *c)


if __name__ == "__main__":
    verify()
    ratio()
    triangle()
    signs()
