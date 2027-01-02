"""Exact scalar model of a stream. The same time basis applies to each parameter."""

from dataclasses import dataclass
from fractions import Fraction as F


def basis(n, i):
    """Discrete polynomials on 0 through n-1. Evaluation at n also works."""
    z = 2 * i - n + 1
    return 1, z, 3 * z * z - n * n + 1


def norms(n):
    """Squared column norms. Zero marks a missing direction on a short prefix."""
    return n, n * (n * n - 1) // 3, 4 * n * (n * n - 1) * (n * n - 4) // 5


def coefficients(n, weights):
    """Compute inner products before scaling for the old rows, excluding the current model."""
    total = [0, 0, 0]
    for i, w in enumerate(weights):
        if i == n:
            break
        if w:
            for j, p in enumerate(basis(n, i)):
                total[j] += p * w
    return total


def missed(weights, size):
    n = len(weights) - 1
    energy = sum(w * w for w in weights[:-1])
    dots = coefficients(n, weights)
    for j, norm in enumerate(norms(n)[:size]):
        if norm:
            energy -= F(dots[j] ** 2, norm)
    return energy


@dataclass
class History:
    """The current iterate is separate. Only push an iterate when retiring it."""

    values: tuple
    count: int = 0
    residual: F = F()

    @classmethod
    def empty(cls, size):
        if size not in (2, 3):
            raise ValueError("use two or three moments")
        return cls((F(),) * size)

    def retire(self, x):
        n = self.count
        size = len(self.values)
        if n >= size:
            estimate = leverage = F()
            for j, total in enumerate(self.values):
                p = basis(n, n)[j]
                h = norms(n)[j]
                estimate += F(total * p, h)
                leverage += F(p * p, h)
            self.residual += (x - estimate) ** 2 / (1 + leverage)
        c, d, *extra = self.values
        self.values = (c + x, d - c + n * x)
        if size == 3:
            self.values += (extra[0] - 6 * d + 2 * (n - 1) * (n * x - c),)
        self.count += 1

    def query(self, current, weights):
        """Return the estimate and squared error certificate in exact arithmetic."""
        if len(weights) != self.count + 1 or sum(weights) == 0:
            raise ValueError("query clock or mass")
        dots = coefficients(self.count, weights)
        value = current * weights[-1]
        for j, norm in enumerate(norms(self.count)[: len(self.values)]):
            if norm:
                value += F(self.values[j] * dots[j], norm)
        error = self.residual * missed(weights, len(self.values))
        return F(value, sum(weights)), error / sum(weights) ** 2
