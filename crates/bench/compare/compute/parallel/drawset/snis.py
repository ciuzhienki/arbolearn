"""Deterministic moments for self-normalized prior draws with replacement.

See snis.md for the integration bound, units, and limits of this comparator.
"""

from collections import Counter
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from fractions import Fraction
from math import exp, expm1, fsum, gcd, isfinite, log, log1p


class _Ambiguous(Exception):
    """Raise precision when the row budget crosses a numerical enclosure."""


def _search(prior, missing, digits):
    """Find adjacent sizes with interval powers. Never form huge exact powers."""
    total = sum(prior)
    # total**r <= 2**(bits*r), including when total is a power of two.
    bits = (total - 1).bit_length()
    weights = Counter(prior)
    bases = [Decimal(total - v) for v in weights]
    copies = list(weights.values())
    lower = Context(prec=digits, rounding=ROUND_FLOOR)
    upper = Context(prec=digits, rounding=ROUND_CEILING)

    def ratio(ctx):
        return ctx.divide(Decimal(missing.numerator), Decimal(missing.denominator))

    tl, th = ratio(lower), ratio(upper)
    if tl <= 0:
        raise ArithmeticError("budget difference beyond decimal exponent range")

    def summary(cols, ctx):
        value = Decimal(0)
        for a, n in zip(cols, copies, strict=True):
            value = ctx.add(value, ctx.multiply(a, n))
        return value

    def bounds(state):
        return summary(state[0], lower), summary(state[1], upper)

    def multiply(x, y):
        return (
            [lower.multiply(a, b) for a, b in zip(x[0], y[0], strict=True)],
            [upper.multiply(a, b) for a, b in zip(x[1], y[1], strict=True)],
        )

    def affordable(power, state):
        lo, hi = bounds(state)
        if lo >= th:
            return True
        if hi < tl:
            return False
        if power * bits <= 8192:
            num = sum(n * (total - w) ** power for w, n in weights.items())
            return Fraction(num, total**power) >= missing
        raise _Ambiguous

    base = (
        [lower.divide(b, total) for b in bases],
        [upper.divide(b, total) for b in bases],
    )
    powers = [base]
    # One draw costs one row. Double until the next size is unaffordable.
    while True:
        z = multiply(powers[-1], powers[-1])
        if not affordable(1 << len(powers), z):
            break
        powers.append(z)
    m = 1 << (len(powers) - 1)
    state = powers[-1]
    for j in range(len(powers) - 2, -1, -1):
        z = multiply(state, powers[j])
        if affordable(m + (1 << j), z):
            m += 1 << j
            state = z
    left, right = bounds(state), bounds(multiply(state, base))
    # The transition probability is (missing_m - missing)/(missing_m - missing_next).
    if m * bits <= 8192:
        u = sum(n * (total - w) ** m for w, n in weights.items())
        v = sum(n * (total - w) ** (m + 1) for w, n in weights.items())
        mix = (u * total - missing * total ** (m + 1)) / (u * total - v)
        return m, float(mix)
    a, b = map(Fraction, left)
    c, d = map(Fraction, right)
    if a <= d:
        raise _Ambiguous
    low = max(Fraction(0), (a - missing) / (b - c))
    high = min(Fraction(1), (b - missing) / (a - d))
    if high < low or high - low > Fraction(1, 10**20):
        raise _Ambiguous
    return m, float((low + high) / 2)


def _size(prior, budget):
    n = len(prior)
    if not 1 <= budget <= n:
        raise ValueError("budget outside the distinct-row range")
    if budget == 1:
        return 1, 0.0
    if budget == n:
        return None, None
    common = gcd(*prior)
    prior = tuple(x // common for x in prior)
    for digits in (64, 128, 256):
        try:
            return _search(prior, n - budget, digits)
        except _Ambiguous:
            pass
    raise ArithmeticError("budget too close to a row-count boundary")


def _integrals(prior, v, m, gamma):
    """Centered first and second moments with a common log-Laplace grid."""
    total = sum(prior)
    scores = [r * u for r, u in zip(prior, v, strict=True)]
    mass = sum(scores)
    p = [r / total for r in prior]
    pi = [w / mass for w in scores]
    ref = max(range(len(pi)), key=pi.__getitem__)
    small = min(v)
    scale = [u / small for u in v]
    gap = [(u - v[ref]) / small for u in v]
    w = [s / (total * small) for s in scores]
    norm = sum(s * s for s in scores)
    # p_i a_i^2 ||unit_i - pi||^2.
    c = [
        r * u * u * (mass * mass - 2 * s * mass + norm) / (total * small**2 * mass**2)
        for r, u, s in zip(prior, v, scores, strict=True)
    ]
    means = [[] for _ in prior]
    bias = [[] for _ in prior]
    errors = []
    for j in range(-250, 21):
        x = exp(j / 5)
        z = x / m
        e = [exp(-a * z) for a in scale]
        decrement = fsum(r * expm1(-a * z) for r, a in zip(p, scale, strict=True))
        if decrement > -0.5:
            lf = log1p(decrement)
        elif value := fsum(r * y for r, y in zip(p, e, strict=True)):
            lf = log(value)
        else:
            # The exact transform is positive even if every product underflows.
            terms = [log(r) - a * z for r, a in zip(prior, scale, strict=True)]
            peak = max(terms)
            lf = peak - log(total) + log(fsum(exp(t - peak) for t in terms))
        mid = exp((m - 1) * lf)
        both = (1 - gamma) * mid + gamma * (1 + 1 / m) * exp(m * lf)
        cross = gamma * (1 + 1 / m) * mid
        if m > 1:
            cross += (1 - gamma) * (1 - 1 / m) * exp((m - 2) * lf)
        # Subtract a fixed exponential before averaging to preserve small biases.
        ref_e = e[ref]
        diff = [
            ref_e * expm1(-d * z) if d >= 0 else -y * expm1(d * z)
            for y, d in zip(e, gap, strict=True)
        ]
        center = fsum(t * d for t, d in zip(pi, diff, strict=True))
        vector = [s * (d - center) for s, d in zip(w, diff, strict=True)]
        factor = x / 5 * both
        for i, u in enumerate(vector):
            means[i].append(factor * w[i] * e[i])
            bias[i].append(factor * u)
        diag = fsum(a * y for a, y in zip(c, e, strict=True))
        square = fsum(u * u for u in vector)
        errors.append(x * x / 5 * (both * diag / m + cross * square))
    return tuple(map(fsum, means)), tuple(map(fsum, bias)), fsum(errors)


def snis(prior, multipliers, q, budget):
    """Compute the prior-draw comparator for an exact or binary64 row budget."""
    p, v, q = tuple(prior), tuple(multipliers), tuple(q)
    if not p or len(p) != len(v) or len(v) != len(q):
        raise ValueError("expected three aligned nonempty vectors")
    if any(type(x) is not int or x <= 0 for x in p + v):
        raise ValueError("positive integer priors and multipliers required")
    if any(type(x) is not int or abs(x) > 10**9 for x in q):
        raise ValueError("expected integer scores in billionths")
    if max(v) > 3000 * min(v):
        raise ValueError("multiplier range exceeds the quadrature bound")
    if type(budget) not in (int, float, Fraction):
        raise ValueError("expected an integer, float or Fraction budget")
    if type(budget) is float and not isfinite(budget):
        raise ValueError("expected a finite budget")
    m, gamma = _size(p, Fraction(budget))
    weights = [a * b for a, b in zip(p, v, strict=True)]
    total, mass = sum(p), sum(weights)
    full = [
        (w * total - r * mass) / (total * mass) for w, r in zip(weights, p, strict=True)
    ]
    if m is None:
        mean = tuple(w / mass for w in weights)
        bias = (0.0,) * len(p)
        mse = 0.0
    elif m == 1 and gamma == 0:
        mean = tuple(r / total for r in p)
        bias = tuple(-x for x in full)
        norm = sum(t * t for t in weights)
        mse = fsum(
            r * (mass**2 - 2 * w * mass + norm) / (total * mass**2)
            for r, w in zip(p, weights, strict=True)
        )
    elif min(v) == max(v):
        mean = tuple(r / total for r in p)
        bias = (0.0,) * len(p)
        mse = (
            (total**2 - sum(t * t for t in p))
            / total**2
            * ((1 - gamma) / m + gamma / (m + 1))
        )
    else:
        mean, bias, mse = _integrals(p, v, m, gamma)
    if m == 1 and gamma:
        # One draw has zero lift. Compute the two-draw gain directly so a
        # tiny mixture probability cannot disappear in (pi - p) + bias.
        lift = gamma * fsum(
            p[i]
            * p[j]
            * (v[i] - v[j])
            * (q[i] - q[j])
            / (total**2 * (v[i] + v[j]) * 10**9)
            for i in range(len(p))
            for j in range(i)
        )
    else:
        score = q[max(range(len(p)), key=p.__getitem__)]
        lift = fsum(
            (d + b) * ((x - score) / 10**9)
            for d, b, x in zip(full, bias, q, strict=True)
        )
    return {
        "m": m,
        "mix": gamma,
        "queries": float(budget),
        "bias2": fsum(b * b for b in bias),
        "mse": mse,
        "lift": lift,
        "mean": mean,
        "dense_limit": m is None,
    }
