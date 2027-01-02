"""Rational bounds for one binary root, including deterministic row reuse."""

from fractions import Fraction as F
from functools import lru_cache
from math import comb, isqrt

ZERO = F(0)
ONE = F(1)
BITS = 88
UNIT = 1 << BITS


def floor(x):
    return F(x.numerator * UNIT // x.denominator, UNIT)


def ceil(x):
    return -floor(-x)


def sqrt(x):
    a = F(isqrt((x.numerator * UNIT**2) // x.denominator), UNIT)
    return a, a if a * a == x else a + F(1, UNIT)


def active(t):
    a, b = sqrt(1 + t * t)
    return t / (1 + b), t / (1 + a)


def cost(t):
    a, b = sqrt(1 + t * t)
    lo, hi = active(t)
    return lo * (2 * a * a + 2 * a - 1) / 3, hi * (2 * b * b + 2 * b - 1) / 3


def exact_weights(t, a, n):
    """Compute probabilities for 1, 3, ..., 2n-1 using rational a."""
    t, a = F(t), F(a)
    if a**2 != 1 + t * t or t <= 0 or a <= 1 or n < 1:
        raise ValueError("require a rational hypotenuse")
    b = 1 / a
    out = [(1 - b) / t]
    for j in range(1, n):
        out.append((2 * j * out[-1] - b * (1 - b * b) ** j / t) / (2 * j + 1))
    return tuple(out)


@lru_cache(maxsize=16)
def series(t):
    """Enclose all retained weights and the omitted mass."""
    t = F(t)
    if not ZERO < t <= 4:
        raise ValueError("cost tables cover scales in (0,4]")
    s_lo, s_hi = sqrt(1 + t * t)
    r = t * t / (1 + t * t)
    l, h = floor((1 - 1 / s_lo) / t), ceil((1 - 1 / s_hi) / t)
    weights = [(l, h)]
    u, v = ONE, ONE
    j = 0
    while True:
        u, v = floor(u * r), ceil(v * r)
        j += 1
        if v <= F(1, 1 << 62):
            break
        l = max(ZERO, floor((2 * j * l - v / (s_lo * t)) / (2 * j + 1)))
        h = ceil((2 * j * h - u / (s_hi * t)) / (2 * j + 1))
        weights.append((l, h))
    return tuple(weights), v


def hit(t, prob):
    """Probability of at least one success among the requested signs."""
    if not 0 <= prob <= 1:
        raise ValueError("probability outside unit interval")
    if not t or not prob:
        return ZERO, ZERO
    if prob == 1:
        return active(t)
    weights, tail = series(t)
    s = 1 - prob
    u, v = floor(s), ceil(s)
    lo = hi = ZERO
    for a, b in weights:
        lo += a * (1 - v)
        hi += b * (1 - u)
        u, v = floor(u * s * s), ceil(v * s * s)
    return floor(lo), ceil(hi + tail)


def contest_hit(mass, lam):
    """Solve at the corner with this set high and all other scores low."""
    a, b = sqrt((lam - 1) ** 2 + 4 * lam * mass)
    return floor((a + 1 - lam) / 2), ceil((b + 1 - lam) / 2)


def contest_low(mass, lam):
    a, b = sqrt((lam + 1) ** 2 - 4 * lam * mass)
    return floor((1 + lam - b) / 2), ceil((1 + lam - a) / 2)


def row_bounds(t, lam, mass):
    """Bound the plan cost and a two-table lower bound for every one-batch plan."""
    t, lam, mass = F(t), F(lam), F(mass)
    if not 0 <= t <= 4:
        raise ValueError("row tables cover scales in [0,4]")
    if lam <= 1 or not 0 <= mass <= 1:
        raise ValueError("require penalty above one and mass in [0,1]")
    l, h = contest_hit(mass, lam)
    lo, hi = hit(t, l)[0], hit(t, h)[1]
    more = contest_hit(mass, 2 * lam)[0]
    less = contest_low(mass, 2 * lam)[0]
    center = (active(t * more)[0] + active(t * less)[0]) / 2
    edge = active(t)[0]
    y = t * (2 * l - 1)
    corner = (edge + (active(y)[0] if y >= 0 else -active(-y)[1])) / 2
    return lo, hi, max(corner, center)


def signed_majority(n):
    """Derivative of the mean majority sign at zero."""
    return F(n * comb(n - 1, (n - 1) // 2), 2 ** (n - 1))


def cheaper():
    """Mass shifts for a partial reversal of the nine-vote rule."""
    t, a = F(3, 4), F(5, 4)
    v = exact_weights(t, a, 5)
    # Expand 2D in the adjacent majority differences.
    coeff = [ZERO] * 5
    for j, c in enumerate((1, -5, 6, -1), start=1):
        scale = F(18 * c, comb(2 * j, j))
        coeff[j] += scale
        coeff[j - 1] -= scale
    eps = min(v[i] / (1 + abs(c)) for i, c in enumerate(coeff)) / 2
    w = tuple(a + eps * b for a, b in zip(v, coeff, strict=True))
    return v, w, eps


def cases():
    for n in (1, 16, 362):
        yield str(n), ((n, F(1, n)),)
    yield "head", ((1, F(4, 5)), (361, F(1, 5 * 361)))


def main():
    lam = F(4)
    for t in (F(1, 4), F(1, 2), ONE, F(2), F(4)):
        print(
            "t",
            t,
            "call",
            float(active(t)[0]),
            "signs",
            float(cost(t)[0]),
            "leaves",
            float(cost(t)[0] * lam / (lam - 1)),
        )
        for name, prior in cases():
            rows = [(n, row_bounds(t, lam, p)) for n, p in prior]
            l, h, r = (sum(n * q[j] for n, q in rows) for j in range(3))
            print(
                f"  {name:4s} rows {float(l):.9f} width {float(h - l):.2g}"
                f" floor {float(r):.9f} factor {float(h / r):.5f}"
            )
    v, w, eps = cheaper()
    print(
        "nine",
        eps,
        "gain",
        sum((2 * j + 1) * (a - b) for j, (a, b) in enumerate(zip(v, w, strict=True))),
    )


if __name__ == "__main__":
    main()
