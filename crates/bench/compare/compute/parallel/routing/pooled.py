"""Exact integrals evaluated in binary64 for independently pooled, unnormalized labels."""

import itertools
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Law:
    name: str
    # An empty support denotes a uniform continuous mean. A constant return is noiseless.
    # Finite items give probability, mean and whether the outcome is constant.
    sides: tuple = ()

    def reward(self, score):
        if not self.sides:
            return score
        a, b = self.sides
        return a[1] + (b[1] - a[1]) * score

    @property
    def upper(self):
        return self.sides[1][0] if self.sides else 0.5

    @property
    def optimum(self):
        return self.reward(1.0)


LAWS = (
    Law("Noise", ((0.5, 3 / 8, False), (0.5, 0.5, True))),
    Law("Reverse", ((0.5, 0.5, True), (0.5, 21 / 40, False))),
    Law("Scarce", ((63 / 64, 3 / 8, False), (1 / 64, 3 / 4, True))),
    Law("Slope"),
    Law("Exact"),
)
RATES = (2, 8, 16)
BUDGETS = (32, 128, 512, 2048)
METHODS = ("Random", "Mean", "Fixed", "Series", "One")
REPEATS = 4096


def design():
    for law, rate, b in itertools.product(LAWS, RATES, BUDGETS):
        m = min(b, max(2, rate**2 // 4))
        if b % m or m <= rate / 2:
            raise ArithmeticError("outside the registered domain")
        yield law, rate, b, m


def series(rate, m):
    term = 1.0
    yield term
    for j in range(1, m + 1):
        term *= rate / j
        yield term


def power(a, b, k):
    """Integrals of (a + bx)^k and x(a + bx)^k on [0,1]."""
    lo = a ** (k + 1)
    hi = (a + b) ** (k + 1)
    z = (hi - lo) / (b * (k + 1))
    first = (((a + b) * hi - a * lo) / (b * (k + 2)) - a * z) / b
    return z, first


def point(q, fixed, rate, method, b, m):
    if method == "Target" or (method in ("Mean", "One") and fixed):
        return math.exp(rate * q)
    if method in ("Random", "Fixed"):
        k = b if method == "Random" else m
        return math.exp(rate / 2) * (1 + rate * (q - 0.5) / k) ** k
    if method in ("Mean", "One"):
        k = m if method == "Mean" else b
        return (1 + q * math.expm1(rate / k)) ** k
    if method == "Series":
        return math.fsum(series(rate * q, m))
    raise ValueError(method)


def pooled(law, rate, b, m, method):
    """Mean weight at a common scale and probability-weighted score."""
    if law.sides:
        low, high = (p * point(q, c, rate, method, b, m) for p, q, c in law.sides)
        z, first = low + high, high
    elif method == "Target" or (method in ("Mean", "One") and law.name == "Exact"):
        z = math.expm1(rate) / rate
        first = z * (1 / (-math.expm1(-rate)) - 1 / rate)
    elif method in ("Mean", "One"):
        k = m if method == "Mean" else b
        z, first = power(1, math.expm1(rate / k), k)
    elif method in ("Random", "Fixed"):
        k = b if method == "Random" else m
        z, first = power(1 - rate / (2 * k), rate / k, k)
        z *= math.exp(rate / 2)
        first *= math.exp(rate / 2)
    elif method == "Series":
        z = math.fsum(x / (j + 1) for j, x in enumerate(series(rate, m)))
        first = math.fsum(x / (j + 2) for j, x in enumerate(series(rate, m)))
    else:
        raise ValueError(method)
    return z * math.exp(-rate / 2), first / z


def results():
    for law, rate, b, m in design():
        _, tau = pooled(law, rate, b, m, "Target")
        for method in METHODS:
            z, mu = pooled(law, rate, b, m, method)
            err = mu - tau
            if method == "Random":
                h = rate / 2
                bound = math.tanh((-h - b * math.log1p(-h / b)) / 4)
                if abs(err) > bound + 1e-11:
                    raise ArithmeticError((law, rate, b, method, err, bound))
            yield (
                law.name,
                rate,
                b,
                method,
                1 if method == "One" else b // m,
                z,
                tau,
                mu,
                err,
            )


if __name__ == "__main__":
    print(
        "law", "rate", "B", "method", "n", "mass", "target", "score", "error", sep="\t"
    )
    for row in results():
        print(*row, sep="\t")
