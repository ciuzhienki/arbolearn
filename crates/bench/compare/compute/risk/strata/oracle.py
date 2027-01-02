"""Check all sampling laws through binomial moments, independently of path counts."""

from collections import Counter
from fractions import Fraction as F
from functools import cache
from math import comb, prod

from integrate import evaluate, law
from skills import BUDGETS, CASES, METHODS, Q, windows


@cache
def coeffs(n, pair, cross, multi):
    """Expand one factor per stratum for clean Guard, Dash, or both."""
    w = Q // n
    p = {(0, 0, 0): 1}
    for i in range(n):
        sub = set(range(i * w, (i + 1) * w))
        a, b = (set(range(*row)) for row in pair)
        a0, b0, both = len(sub - a), len(sub - b), len(sub - (a | b))
        if cross:
            a0 = 2 * a0 - w
        result = Counter()
        for (x, y, z), v in p.items():
            result[x, y, z] += v
            result[x + 1, y, z] += v * a0
            if multi:
                result[x, y + 1, z] += v * b0
                result[x, y, z + 1] += v * both
        p = result
    return {k: F(v, w ** sum(k)) for k, v in p.items()}


@cache
def clean_moments(seq, n, cross, full):
    """Average over subsets of labelled trajectories with a fixed overlap."""
    columns = [coeffs(n, row, cross, full) for row in seq]
    out = Counter()
    for key in columns[0]:
        a, b, c = key
        ways = comb(n, a) * comb(n - a, b) * comb(n - a - b, c)
        out[a + c, b + c] += prod(column[key] for column in columns) / ways ** (
            len(seq) - 1
        )
    if not cross:
        return out
    # Number of paths with the same sign across the two coordinates.
    return {
        (k, 0): comb(n, k)
        * sum(comb(k, j) * out[j, 0] / comb(n, j) for j in range(k + 1))
        / 2**k
        for k in range(n + 1)
    }


def invert(moment, n, m):
    p = Counter()
    for (a, b), v in moment.items():
        for i in range(a + 1):
            for j in range(b + 1):
                p[n - i, m - j] += v * comb(a, i) * comb(b, j) * (-1) ** (a + b - i - j)
    return {k: v for k, v in p.items() if v}


@cache
def independent(seq, n, cross, arm):
    cs = tuple((pair[arm], (0, 0)) for pair in seq)
    return {
        k: v for (k, _), v in invert(clean_moments(cs, n, cross, False), n, 0).items()
    }


@cache
def pairwise(seq, cross):
    if cross:
        p = 2 * F(seq[0][1][1], Q) * (1 - F(seq[0][1][1], Q))
        return 0, p, 1 - p
    z = [tuple(set(range(*w)) for w in row) for row in seq]
    true = [prod(1 - F(len(pair[a]), Q) for pair in z) for a in (0, 1)]
    return 1 - true[0], 1 - true[1], prod(1 - F(len(x | y), Q) for x, y in z)


def distribution(name, q, m, g, d):
    seq = tuple(windows(name, q))
    cross = name == "Cross"
    if m == "Latin" or (m == "Joint" and cross):
        a, b = (independent(seq, n, cross, i) for i, n in enumerate((g, d)))
        return {(x, y): j * k for x, j in a.items() for y, k in b.items()}
    if m == "Joint":
        if g != d:
            raise ValueError("Joint needs equal sizes")
        return invert(clean_moments(seq, g, False, True), g, g)
    a, b, z = pairwise(seq, cross)
    if m == "IID":
        z = (1 - a) * (1 - b)
    one = {(0, 0): z, (0, 1): 1 - a - z, (1, 0): 1 - b - z, (1, 1): a + b + z - 1}
    # Product of per-placement bivariate polynomials, extra unpaired coordinates omitted.
    p = {(0, 0): 1}
    for i in range(max(g, d)):
        out = Counter()
        for (x, y), v in p.items():
            for (u, w), mass in one.items():
                out[x + (u if i < g else 0), y + (w if i < d else 0)] += v * mass
        p = out
    return {k: v for k, v in p.items() if v}


def verify(name, q, method, n, g):
    d = n - g
    p = CASES[name]
    raw = distribution(name, q, method, g, d)
    a, b, expected = law(name, q, method, g, d)
    if (a, b) != pairwise(tuple(windows(name, q)), name == "Cross")[:2]:
        raise ArithmeticError("incorrect deployment law")
    if sum(raw.values()) != 1 or min(raw.values()) <= 0:
        raise ArithmeticError("invalid mass")
    total = sum(expected.values())
    if raw != {ij: F(weight, total) for ij, weight in expected.items() if weight}:
        raise ArithmeticError((name, q, method, g, d))
    fixed = (-p.ticks - p.fee - 100 * a, -p.ticks - 100 * b)
    choose0 = sum(
        prob for (i, j), prob in raw.items() if -p.fee - 100 * F(i, g) > -100 * F(j, d)
    )
    score = choose0 * fixed[0] + (1 - choose0) * fixed[1]
    variance = sum(
        prob * (100 * (F(i, g) - F(j, d) + b - a)) ** 2 for (i, j), prob in raw.items()
    )
    actual = evaluate(name, q, method, n, g)
    if score != actual[0] or max(fixed) - score != actual[1] or variance != actual[-1]:
        raise ArithmeticError("incorrect scores")


if __name__ == "__main__":
    count = 0
    for name, p in CASES.items():
        for q in p.test + p.dev + p.valid:
            for n in BUDGETS:
                for method in METHODS:
                    options = (
                        (n // 2,) if method == "Joint" else (n // 2, n // 4, 3 * n // 4)
                    )
                    for g in options:
                        verify(name, q, method, n, g)
                        count += 1
    print(f"Verified {count} exact distributions.")
