"""Rational checks of the explicit bounds and a rare-label failure."""
# usage: python3 -BS uniform.py

from fractions import Fraction as F
from itertools import product

from exchange import cases, domain, trial
from joint import check, closed
from sparse import l2, target


def geometry(case):
    p, _, _, _, m, x = case

    def law(scores):
        values = [a * b for a, b in zip(p, scores, strict=True)]
        return [F(v, sum(values)) for v in values]

    u = law(m)
    teacher = law(x)
    v = [(a + b) / 2 for a, b in zip(u, teacher, strict=True)]
    delta = [(a - b) / (a + b) for a, b in zip(u, teacher, strict=True)]
    return u, teacher, v, delta


def imbalance(case):
    c, _, _, _, m, x = case
    _, _, v, delta = geometry(case)
    d = max(map(abs, delta))
    _, chosen = domain(closed(case), m, x)
    for i in range(len(c)):
        slots = [(s, mass / v[i]) for (j, s), mass in chosen.items() if i == j]
        check(sum(w for _, w in slots) == 1, "slot law")
        check(sum(h * w for h, w in slots) == delta[i], "imbalance mean")
        check(sum(abs(h) * w for h, w in slots) <= d, "imbalance bound")


def logarithm(a):
    z = (a - 1) / (a + 1)
    check(abs(z) <= F(2, 3), "series range")
    center = 2 * sum(z**j / j for j in range(1, 80, 2))
    error = 2 * abs(z) ** 81 / (81 * (1 - z * z))
    return center, error


def divergence(case):
    u, teacher, _, _ = geometry(case)
    total = tail = F(0)
    for a, b in zip(u, teacher, strict=True):
        estimate, error = logarithm(b / a)
        total += estimate * b
        tail += error * b
    return total - tail, total + tail


def rare(k):
    case = (999, 1), k, 1, 5, (5, 5), (5, 1)
    (_, both, short), _ = trial(case)
    lo, hi = divergence(case)
    lower, upper = k * short / (4 * hi), k * short / (4 * lo)
    check(F(111, 100) < lower <= upper and k * both / (4 * lo) < F(743, 1000), "rare")
    if k == 2:
        check(F(11143, 10000) < lower <= upper < F(11145, 10000), "finite witness")
        check(short == F(166255911, 156000100000), "second moment")
    return float(lower), float(upper), float(k * both / (4 * lo))


def verify(case):
    counts, k, _, _, m, x = case
    base, _, v, delta = geometry(case)
    d = max(map(abs, delta))
    t = sum(w * h * h for w, h in zip(v, delta, strict=True))
    lo, _ = divergence(case)
    check(lo >= 2 * t / (1 + d / 3), "entropy")
    bound = 8 * t * (1 + F(23, 3) * d**2 / (1 - d**2)) / k
    norm = l2(target(counts, m, x))
    (previous, both, one), _ = trial(case)
    check(max(both, one) <= bound, "uniform")
    b = k // 2 + 1
    check(
        max(previous, both) <= 4 * lo / b - (2 * b - b % 2) * norm / b**2, "allocation"
    )
    check(sum(base) == 1, "marginal")


if __name__ == "__main__":
    n = 0
    for scores in product(range(1, 5), repeat=6):
        for counts in ((1, 1, 1), (3, 9, 1), (1, 2, 997)):
            imbalance((counts, 2, 1, 4, scores[:3], scores[3:]))
            n += 1
    print("role laws", n, flush=True)
    tested = 0
    for case, direction in cases():
        if direction is None:
            verify(case)
            tested += 1
    print("finite", tested)
    for k in range(2, 6):
        print("rare", k, *rare(k))
