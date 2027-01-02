"""Action labels and an independent discounted matrix Bellman calculation."""

from functools import cache
from math import fsum, isclose, sqrt
from typing import NamedTuple

from plant import GAMMA, D, K, S, require


class Target(NamedTuple):
    optimum: float
    best: float
    unit: float

    def loss(self, u):
        return ((u - self.optimum) / S) ** 2

    def value(self, u):
        return self.best - self.unit * self.loss(u)


def target(c, x, y):
    cost = GAMMA if c.delay else 1
    z = c.a * x + y if c.delay else x
    a = GAMMA * c.b**2
    b = D * (1 - GAMMA * c.a**2) - a * cost
    p = (sqrt(b**2 + 4 * a * D * cost) - b) / (2 * a)
    d = D + a * p
    action = -GAMMA * c.a * c.b * p * z / d
    variance = c.noisy * 0.25**2
    offset = GAMMA * variance * (1 + c.a**2 * p if c.delay else p) / (1 - GAMMA)
    best = -K * (c.delay * x**2 + p * z**2 + offset)
    return Target(action, best, K * d * S**2)


def dot(u, v):
    return fsum(x * y for x, y in zip(u, v, strict=True))


def apply(h, v):
    return tuple(dot(row, v) for row in h)


@cache
def matrix(a, b, delay, noisy):
    # Two basis columns. Iterate from a zero horizon without reducing the state.
    columns = ((a, 0), (int(delay), 0))
    control = (0, b) if delay else (b, 0)
    h, constant = ((0.0, 0.0), (0.0, 0.0)), 0.0
    g = 7 / 8
    for _ in range(400):
        hb = apply(h, control)
        denominator = 1 / 4 + g * dot(control, hb)
        linear = tuple(g * dot(v, hb) for v in columns)
        updated = tuple(
            tuple(
                int(i == j == 0)
                + g * dot(u, apply(h, v))
                - linear[i] * linear[j] / denominator
                for j, v in enumerate(columns)
            )
            for i, u in enumerate(columns)
        )
        shifted = g * (constant + noisy * h[0][0] / 16)
        if abs(shifted - constant) < 5e-16 and all(
            abs(x - y) < 1e-15
            for old, new in zip(h, updated, strict=True)
            for x, y in zip(old, new, strict=True)
        ):
            return h, constant, tuple(-z / denominator for z in linear)
        h, constant = updated, shifted
    raise ArithmeticError("Bellman iteration did not converge")


def verified(c, menu):
    ref = target(c, c.x, c.y)
    h, bias, gain = matrix(c.a, c.b, c.delay, c.noisy)

    def close(x, y):
        require(isclose(x, y, rel_tol=5e-13, abs_tol=5e-14), "label mismatch")

    close(dot((c.x, c.y), gain), ref.optimum)
    for u in (*menu.actions, menu.state.mean, ref.optimum):
        returns = []
        for error in (-c.noisy / 4, c.noisy / 4):
            xy = (
                c.a * c.x + (c.y if c.delay else c.b * u) + error,
                c.b * u if c.delay else 0,
            )
            cost = c.x**2 + u**2 / 4 + 7 / 8 * (dot(xy, apply(h, xy)) + bias)
            returns.append(-cost / 32)
        close(fsum(returns) / 2, ref.value(u))
    return ref
