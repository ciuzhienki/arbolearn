"""Verify feature moments from a two-role ticket process with rational arithmetic."""
# usage: python3 -BS features.py

from collections import defaultdict
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import cache
from itertools import product

from oracle import check, normalize, tickets


def together(p, s, m, x):
    """Absorb each self-loop. Resolve the two acceptance tests on a common uniform."""

    @cache
    def visit(prefix, first, second):
        stay = 0
        result = defaultdict(F)
        for i, prob in enumerate(p):
            order = prefix if i in prefix else (*prefix, i)
            a = i if first is None else first
            b = i if second is None else second
            result[order, a, b] += prob * s
            lo, hi = sorted((m[i], x[i]))
            for w, j, k in (
                (lo - s, a, b),
                (hi - lo, a if m[i] == hi else first, b if x[i] == hi else second),
                (1 - hi, first, second),
            ):
                if not w:
                    continue
                if (order, j, k) == (prefix, first, second):
                    stay += prob * w
                else:
                    for atom, mass in visit(order, j, k).items():
                        result[atom] += prob * w * mass
        return {k: q / (1 - stay) for k, q in result.items()}

    result = visit((), None, None)
    visit.cache_clear()
    return result


def joint(p, s, m, x):
    result = defaultdict(F)
    left, right = defaultdict(F), defaultdict(F)
    for (order, a, b), mass in together(p, s, m, x).items():
        left[order, a] += mass
        right[order, b] += mass
        result[a, b] += mass
    check(left == tickets(p, s, m), "left marginal given order")
    check(right == tickets(p, s, x), "right marginal given order")
    return result


def variance(table, h, delta):
    result = mean = 0
    for (i, j), p in table.items():
        for (k, l), q in table.items():
            value = (h[i, l] + h[k, j]) / 2
            result += p * q * (value - delta) ** 2
            mean += p * q * value
    check(mean == delta, "feature bias")
    return result


def moment(table, u, pi, rho, phi):
    indices = range(len(u))
    ratios = [b / a for a, b in zip(u, pi, strict=True)]
    h = {}
    for i, j in product(indices, repeat=2):
        t, z = ratios[i], ratios[j]
        h[i, j] = (t - z) / (t + z) * (phi[i] - phi[j])
    delta = sum((pi[i] - u[i]) * phi[i] for i in indices)
    var = variance(table, h, delta)
    second = sum(u[i] * pi[j] * h[i, j] ** 2 for i, j in product(indices, repeat=2))
    f = [sum(pi[j] * h[i, j] for j in indices) - delta for i in indices]
    g = [sum(u[j] * h[j, i] for j in indices) - delta for i in indices]
    saving = sum(q * (f[i] - g[j]) ** 2 for (i, j), q in table.items()) / 2
    check(
        sum(q * f[i] * g[j] for (i, j), q in table.items())
        == sum(rho[i] * f[i] * g[i] for i in indices),
        "covariance",
    )
    check(second - delta**2 - var >= saving, "projected saving")
    return var


def verify(p, s, m, x, *, absorb):
    indices = range(len(p))
    u = normalize([p[i] * m[i] for i in indices])
    pi = normalize([p[i] * x[i] for i in indices])
    z = sum(p[i] * max(m[i], x[i]) for i in indices)
    rho = [p[i] * min(m[i], x[i]) / z for i in indices]
    table = {}
    for i, j in product(indices, repeat=2):
        mass = (
            (rho[i] if i == j else 0)
            + p[i] * max(0, m[i] - x[i]) * pi[j] / z
            + u[i] * p[j] * max(0, x[j] - m[j]) / z
        )
        if mass:
            table[i, j] = mass
    if absorb:
        check(table == joint(p, s, m, x), "joint mass")
    bound = sum(
        4 * (a - b) ** 2 / (a + b) - F(2, 3) * max(0, a - b) ** 3 / (a * (a + b))
        for a, b in zip(u, pi, strict=True)
    )
    # All sign partitions modulo global sign. Include one non-collinear example.
    for signs in product((-1, 1), repeat=len(p) - 1):
        check(moment(table, u, pi, rho, (1, *signs)) <= bound, "feature bound")
    vectors = [(1, 0), (F(-3, 5), F(4, 5)), (0, -1), (F(5, 13), F(12, 13))]
    var = sum(
        moment(table, u, pi, rho, coord)
        for coord in zip(*vectors[: len(p)], strict=True)
    )
    check(var <= bound, "non-collinear bound")


def counterexample():
    e = F(1, 10_000)
    law = {(0, 0): 1 - 11 * e, (2, 0): 2 * e, (1, 1): 36 * e / 5, (1, 2): 9 * e / 5}
    indices = range(3)
    u = [sum(q for (i, _), q in law.items() if i == k) for k in indices]
    pi = [sum(q for (_, j), q in law.items() if j == k) for k in indices]
    ratio = [pi[i] / u[i] for i in indices]
    phi = (-1, 1, 1)
    h = {
        (i, j): (ratio[i] - ratio[j]) / (ratio[i] + ratio[j]) * (phi[i] - phi[j])
        for i, j in product(indices, repeat=2)
    }
    risk = variance(law, h, sum((pi[i] - u[i]) * phi[i] for i in indices))

    def dec(x):
        return Decimal(x.numerator) / Decimal(x.denominator)

    with localcontext() as ctx:
        ctx.prec = 60
        kl = sum(dec(pi[i]) * dec(ratio[i]).ln() for i in indices)
        return dec(risk) / kl


def run():
    s = F(1, 4)
    for prior in ((1, 5), (1, 1, 1), (13, 5, 2), (1, 1, 3, 16)):
        p = normalize(prior)
        levels = (s, F(2, 3), F(1)) if len(p) <= 3 else (s, F(1))
        grid = list(product(levels, repeat=len(p)))
        for m, x in product(grid, repeat=2):
            verify(p, s, m, x, absorb=len(p) <= 3)
        print(prior, len(grid) ** 2, flush=True)
    print("unrestricted ratio", counterexample())


if __name__ == "__main__":
    run()
