"""Analytic fixed proposal laws. No project modules or model calls."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import comb, exp, fsum, sqrt


@dataclass(frozen=True)
class Case:
    name: str
    p: float
    q0: float
    q1: float
    constant: bool = False

    def target(self, rate):
        return self.p / (self.p + (1 - self.p) * exp(rate * (self.q0 - self.q1)))

    def value(self, x):
        return self.q0 + (self.q1 - self.q0) * x


CASES = (
    Case("Even", 0.5, 0.25, 0.75),
    Case("Rare", 1 / 64, 3 / 8, 7 / 8),
    Case("Low", 0.5, 1 / 16, 3 / 16),
    Case("Noise", 0.5, 3 / 8, 0.5, True),
    Case("Tied", 0.5, 0.5, 0.5, True),
)
RATES = (2, 8, 16)
SIZES = (0, 2, 8, 32, 128)
METHODS = ("Group", "Rows", "Pair", "Twins", "Split")


@lru_cache(maxsize=1024)
def counts(n, p):
    return tuple((i, comb(n, i) * p**i * (1 - p) ** (n - i)) for i in range(n + 1))


def conditional(case, rate, b, method, n):
    """Yield (probability, second mass) given n of B rows at label 1."""
    m = b - n
    if n == 0 or m == 0:
        yield 1.0, n / b
        return
    a = counts(m, case.q0)
    z = ((n * case.q1, 1.0),) if case.constant else counts(n, case.q1)
    if method == "Pair":
        # Uniform unordered pair, with the winner integrated out.
        for (i, u), (j, v) in product(a, z):
            yield u * v, n / b + (m * j - n * i) / (b * (b - 1))
    elif method == "Rows":
        w = exp(rate) - 1
        right = n * exp(rate * case.q1)
        for (i, u), (j, v) in product(a, z):
            r = right if case.constant else n + w * j
            yield u * v, r / (m + w * i + r)
    else:
        p = case.p if method == "Split" else n / b
        left = tuple(((1 - p) * exp(rate * i / m), u) for i, u in a)
        right = tuple((p * exp(rate * j / n), v) for j, v in z)
        for (l, u), (r, v) in product(left, right):
            yield u * v, r / (l + r)


def stats(rows, target):
    """Integrate within each count first, then combine centered moments."""
    chunks = []
    for chance, outcomes in rows:
        part = list(outcomes)
        x = fsum(w * z for w, z in part)
        variance = fsum(w * (z - x) ** 2 for w, z in part)
        absolute = fsum(w * abs(z - target) for w, z in part)
        chunks.append((chance, x, variance, absolute))
    mu = fsum(p * x for p, x, _, _ in chunks)
    var = fsum(p * (v + (x - mu) ** 2) for p, x, v, _ in chunks)
    tv = abs(mu - target)
    return {
        "second": mu,
        "moment2": var + mu * mu,
        "sd": sqrt(var),
        "RMSE": sqrt(var + tv * tv),
        "TV": tv,
        "mean_packet_TV": fsum(p * e for p, _, _, e in chunks),
    }


def packet(case, rate, b, method, *, supplied=False):
    if method not in METHODS or b < 0 or b % 2:
        raise ValueError("unknown rule or invalid even budget")
    p, tau = case.p, case.target(rate)
    scale = 2 if method == "Twins" else 1
    proposals = 0 if method == "Split" else b // scale
    if not b:
        proposals = int(not supplied)
        rows = [(1, [(1, p)] if supplied else [(1 - p, 0), (p, 1)])]
    elif method == "Split":
        rows = [(1, conditional(case, rate, b, method, b // 2))]
    else:
        rows = [
            (prob, conditional(case, rate, b, method, k * scale))
            for k, prob in counts(proposals, p)
        ]
    result = stats(rows, tau)
    miss = (1 - p) ** proposals if proposals else 0
    only = p**proposals if proposals else 0
    gap = case.q1 - case.q0
    x = result["second"]
    if not only - 1e-12 <= x <= 1 - miss + 1e-12:
        raise ArithmeticError("missing-label bound")
    if method == "Pair" and b and abs(x - p - p * (1 - p) * gap) > 1e-12:
        raise ArithmeticError("pair identity")
    result.update(
        optimal=x if gap else 1,
        value=case.value(x),
        regret=gap * (1 - x),
        severe=(1 - x) if gap >= 0.5 else 0,
        charged=b,
        used=b,
        proposals=proposals,
        distinct=2 - miss - only,
        miss_second=miss,
        TV_floor=max(0, tau - (1 - miss), only - tau),
        RMSE_floor=sqrt(miss * tau**2 + only * (1 - tau) ** 2),
    )
    return result


def continuous(rate, b):
    """Expected coordinate for Bernoulli(x) with uniform labels on [0,1]."""
    if not b:
        return {"Group": 0.5, "Rows": 0.5, "Pair": 0.5, "Twins": 0.5}
    w = exp(rate)
    group = fsum(
        prob * (2 * k * w + b - k) / (3 * (k * w + b - k)) for k, prob in counts(b, 0.5)
    )
    n = b // 2
    z = exp(rate / 2)
    mass = []
    for j in range(n + 1):
        for k in range(n - j + 1):
            i = n - j - k
            prob = comb(n, j) * comb(n - j, k) / (3**n)
            mass.append(prob * (i + 2 * j * z + 3 * k * w) / (4 * (i + j * z + k * w)))
    return {"Group": group, "Rows": group, "Pair": 7 / 12, "Twins": fsum(mass)}


def limits(rate):
    """Bernoulli(x) returns and two hidden Noise bands on a uniform menu."""
    root = exp(rate / 2)
    top = exp(rate)
    low = (5 + 3 * top) / 8
    twice = ((5 + 3 * root) / 8) ** 2
    return {
        "uniform_target": 1 / (1 - exp(-rate)) - 1 / rate,
        "uniform_Group": (1 + 2 * top) / (3 * (1 + top)),
        "uniform_Twins": (1 + 2 * root + 3 * top) / (4 * (1 + root + top)),
        "band_target": 1 / (1 + exp(-rate / 8)),
        "band_Group": root / (low + root),
        "band_Twins": root / (twice + root),
        "band_Pair": 17 / 32,
    }
