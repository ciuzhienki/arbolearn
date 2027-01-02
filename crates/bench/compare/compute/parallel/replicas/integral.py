"""Finite self-normalized moments under two continuous proposal laws."""

from dataclasses import dataclass
from functools import lru_cache
from math import ceil, exp, expm1, fsum, sqrt, tanh


@dataclass(frozen=True)
class Atom:
    probability: float
    weight: float
    score: float
    score2: float
    upper: float


def target(law, rate):
    if law == "Slope":
        return 1 / (-expm1(-rate)) - 1 / rate
    if law == "Noise":
        return 1 / (1 + exp(-rate / 8))
    raise ValueError("unknown law")


@lru_cache(maxsize=32)
def atoms(law, rate, m):
    if m < 1:
        raise ValueError("positive replication required")
    rows = []
    if law == "Slope":
        # Conditional on k ones the coordinate has a Beta(k+1, m-k+1) law.
        total = 1 << (m + 1)
        term = 1
        mass = 0
        for k in range(m + 1):
            mass += term
            first = (k + 1) / (m + 2)
            rows.append(
                Atom(
                    1 / (m + 1),
                    exp(rate * k / m),
                    first,
                    first * (k + 2) / (m + 3),
                    mass / total,
                )
            )
            term = term * (m + 1 - k) // (k + 1)
    elif law == "Noise":
        total = 2 * 8**m
        term = 5**m
        for k in range(m + 1):
            rows.append(Atom(term / total, exp(rate * k / m), 0, 0, 0))
            term = term * 3 * (m - k) // (5 * (k + 1))
        rows.append(Atom(0.5, exp(rate / 2), 1, 1, 1))
    else:
        raise ValueError("unknown law")
    if abs(fsum(a.probability for a in rows) - 1) > 1e-14:
        raise ArithmeticError("candidate count mass")
    return tuple(rows)


def population(rows):
    """Infinite-candidate score and second-moment ratios at fixed m."""
    z = fsum(a.probability * a.weight for a in rows)
    mu = fsum(a.probability * a.weight * a.score for a in rows) / z
    c = fsum(a.probability * (a.weight / z) ** 2 for a in rows)
    v = fsum(
        a.probability * (a.weight / z) ** 2 * (a.score2 - 2 * mu * a.score + mu**2)
        for a in rows
    )
    return mu, c, max(0, v)


def integrand(rows, n, x):
    time = exp(x) / n
    v = [time * a.weight for a in rows]
    base = [a.probability * exp(-t) for t, a in zip(v, rows)]
    weighted = [p * t for p, t in zip(base, v)]
    total = fsum(base)
    linear = n * total ** (n - 1)
    cross = n * (n - 1) * total ** (n - 2) if n > 1 else 0
    h = fsum(p * a.score for p, a in zip(weighted, rows))
    g = fsum(p * a.upper for p, a in zip(weighted, rows))
    h2 = fsum(t * p * a.score2 for t, p, a in zip(v, weighted, rows))
    g2 = fsum(t * p * a.upper for t, p, a in zip(v, weighted, rows))
    return (
        linear * h,
        linear * h2 + cross * h * h,
        linear * g,
        linear * g2 + cross * g * g,
    )


def moments(rows, n, rate, *, mesh=4):
    """First and second moments of the primary score and upper-half mass."""
    if n == 1:
        f, g, u = (
            fsum(a.probability * getattr(a, k) for a in rows)
            for k in ("score", "score2", "upper")
        )
        return f, g, u, u
    samples = (
        integrand(rows, n, j / mesh) for j in range(-(40 + rate) * mesh, 4 * mesh + 1)
    )
    return tuple(fsum(column) / mesh for column in zip(*samples))


def required(bias, var, epsilon=0.05):
    margin = epsilon**2 - bias**2
    if margin <= 0:
        return 1 if margin == 0 and var == 0 else None
    return max(1, ceil(var / margin))


def cell(law, rate, b, m, *, verify=False):
    if b <= 0 or m <= 0 or b % m:
        raise ValueError("m must divide B")
    n = b // m
    rows = atoms(law, rate, m)
    tau = target(law, rate)
    mu, c, v = population(rows)
    actual = moments(rows, n, rate)
    if verify:
        fine = moments(rows, n, rate, mesh=8)
        delta = max(abs(x - y) for x, y in zip(actual, fine, strict=True))
        if delta > 1e-10:
            raise ArithmeticError((law, rate, b, m, delta))
    x, y, h, k = actual
    if not (x * x - 1e-12 <= y <= x + 1e-12 and h * h - 1e-12 <= k <= h + 1e-12):
        raise ArithmeticError("invalid second moments")
    var = max(0, y - x * x)
    var_h = max(0, k - h * h)
    diff = (h - 0.5) ** 2
    miss = 2.0 ** (-n)
    lower = max(miss, diff / (diff + var_h) if h < 0.5 else 0)
    upper = min(1 - miss, var_h / (diff + var_h) if h > 0.5 else 1)
    return_mean = x if law == "Slope" else (3 + x) / 8
    optimum = 1 if law == "Slope" else 0.5
    tilt = tanh(rate * rate / (32 * m))
    root = (sqrt(v) + sqrt(max(0, c - 1))) / sqrt(n)
    mean_bound = min(1, root * sqrt(max(0, c - 1) / n))
    rmse = sqrt(var + (x - tau) ** 2)
    if (
        abs(mu - tau) > tilt + 1e-10
        or abs(x - mu) > mean_bound + 1e-10
        or rmse > root + tilt + 1e-10
        or lower > upper + 1e-10
    ):
        raise ArithmeticError("analytical bound failed")
    return {
        "target": tau,
        "population": mu,
        "mean": x,
        "noise_shift": mu - tau,
        "finite_shift": x - mu,
        "bias": abs(x - tau),
        "sd": sqrt(var),
        "rmse": rmse,
        "value": return_mean,
        "regret": optimum - return_mean,
        "severe": 1 - h if law == "Slope" else 0,
        "upper_mass": h,
        "risk_lower": lower,
        "risk_upper": upper,
        "packets": required(x - tau, var),
        "weight_ratio": c,
        "tilt_bound": tilt,
        "mean_bound": mean_bound,
        "rmse_bound": min(1, root + tilt),
    }
