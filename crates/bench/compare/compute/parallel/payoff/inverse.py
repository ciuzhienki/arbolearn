"""Audit a finite reverse KL plan from the actual execution law using exact fractions."""

from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil, isfinite
from typing import NamedTuple

Number = int | float | Fraction
Vector = tuple[Number, ...]


@dataclass(frozen=True, slots=True)
class Row:
    """One state. Use sense 1 for maximizing and -1 for minimizing."""

    value: Number
    penalty: Number
    prior: Vector
    policy: Vector
    rewards: Vector
    transitions: tuple[Vector, ...]
    proxy: Vector | None = field(default=None, kw_only=True)
    sense: int = field(default=1, kw_only=True)


class Interval(NamedTuple):
    """Bounds on V minus J at every state of one layer."""

    lower: Fraction
    upper: Fraction

    @property
    def radius(self):
        return max(abs(self.lower), abs(self.upper))


def _fraction(x):
    if type(x) not in (int, float, Fraction):
        raise TypeError("expected an integer, float, or Fraction")
    if type(x) is float and not isfinite(x):
        raise ValueError("nonfinite coefficient")
    return Fraction(x)


def normalize(weights):
    """Use only when the sampler draws in exact proportion to these weights."""
    values = tuple(map(_fraction, weights))
    if not values or min(values) < 0 or not (total := sum(values)):
        raise ValueError("expected nonnegative weights with positive total")
    return tuple(x / total for x in values)


def cdf_grid(cuts, bits):
    """First cut strictly above a uniform integer divided by two to the given power."""
    if type(bits) is not int or bits < 0:
        raise ValueError("invalid bit count")
    n = 1 << bits
    prev = Fraction(0)
    law = []
    for cut in map(_fraction, cuts):
        if not prev <= cut <= 1:
            raise ValueError("invalid cumulative thresholds")
        law.append(Fraction(ceil(n * cut) - ceil(n * prev), n))
        prev = cut
    if prev != 1:
        raise ValueError("include the final cut at one")
    return tuple(law)


def _law(values, *, positive=False):
    p = tuple(map(_fraction, values))
    if sum(p) != 1 or min(p) < 0 or (positive and not min(p)):
        raise ValueError("invalid distribution or missing required support")
    return p


def _dot(p, x):
    return sum(a * b for a, b in zip(p, x, strict=True))


def _inverse(value, penalty, prior, proxy, sense):
    if type(sense) is not int or sense not in (1, -1) or penalty <= 0:
        raise ValueError("expected sense 1 or -1 and a positive penalty")
    return tuple(
        value + sense * penalty * (1 - a / z) for a, z in zip(prior, proxy, strict=True)
    )


def scores(value, penalty, prior, proxy, *, sense=1):
    """Recover scores whose raw return is value and whose posterior is proxy."""
    return _inverse(
        _fraction(value),
        _fraction(penalty),
        _law(prior, positive=True),
        _law(proxy, positive=True),
        sense,
    )


def _local(row, after):
    u = _fraction(row.value)
    prior = _law(row.prior, positive=True)
    p = _law(row.policy)
    z = _law(p if row.proxy is None else row.proxy, positive=True)
    q = _inverse(u, _fraction(row.penalty), prior, z, row.sense)
    base = tuple(
        _fraction(g) + _dot(_law(kernel), after)
        for g, kernel in zip(row.rewards, row.transitions, strict=True)
    )
    error = tuple(x - y for x, y in zip(q, base, strict=True))
    deployment = u - _dot(p, base)
    slope = normalize(z_i * z_i / a for z_i, a in zip(z, prior, strict=True))
    tangent = _dot(slope, error)
    # The supporting plane controls one side. Monotonicity covers the other.
    if row.sense == 1:
        return u, deployment, min(error), tangent
    return u, deployment, tangent, max(error)


def audit(layers, terminal):
    """Return a signed interval per layer in chronological order, including terminal."""
    after = tuple(map(_fraction, terminal))
    if not after:
        raise ValueError("empty terminal layer")
    result = [Interval(Fraction(0), Fraction(0))]
    for layer in reversed(layers):
        entries = [_local(row, after) for row in layer]
        if not entries:
            raise ValueError("empty decision layer")
        after, execution, low, high = zip(*entries, strict=True)
        suffix = result[-1]
        result.append(
            Interval(
                suffix.lower + min(execution) - max(high),
                suffix.upper + max(execution) - min(low),
            )
        )
    return tuple(reversed(result))
