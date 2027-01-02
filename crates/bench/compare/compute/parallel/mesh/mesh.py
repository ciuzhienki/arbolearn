"""Balanced interpolation for two-state maps on proved input intervals."""

from fractions import Fraction as F
from math import ceil
from typing import NamedTuple


def sweep(steps, terminal, compose, apply):
    """Compute all suffixes. Compose earlier steps on the left."""
    if not steps or len(steps) & (len(steps) - 1):
        raise ValueError("a power of two is required")
    levels = [steps]
    while len(steps) > 2:
        steps = [
            compose(left, right, len(levels))
            for left, right in zip(steps[::2], steps[1::2], strict=True)
        ]
        levels.append(steps)
    future = [terminal]
    for level in reversed(levels):
        if len(level) > 1:
            children = []
            for right, end in zip(level[1::2], future, strict=True):
                children.extend((apply(right, end), end))
            future = children
    first = apply(levels[0][0], future[0])
    return [first, *future], levels


def intervals(bounds, final_radius):
    """Use (abs(D(0)), K) or proved upper bounds for each time step."""
    if final_radius < 0 or any(a < 0 or not 0 <= k <= 1 for a, k in bounds):
        raise ValueError("invalid bound")

    def compose(left, right, _):
        a, k = left
        b, m = right
        return a + k * b, k * m

    radii, _ = sweep(bounds, final_radius, compose, lambda p, x: p[0] + p[1] * x)
    return [(-r, r) for r in radii]


class Table(NamedTuple):
    domain: tuple[F, F]
    values: tuple[tuple[F, F], ...]

    def __call__(self, x):
        left, right = self.domain
        if not left <= x <= right:
            raise ValueError("outside the input interval")
        if left == right:
            return self.values[0]
        n = len(self.values) - 1
        u = F((x - left) * n, right - left)
        i = min(n - 1, int(u))
        return tuple(
            a + (u - i) * (b - a)
            for a, b in zip(self.values[i], self.values[i + 1], strict=True)
        )

    def difference(self, x):
        a, b = self(x)
        return b - a

    def after(self, inner, cells):
        """Compose the two coordinates, then sample on the inner domain."""

        def pair(x):
            base, top = inner(x)
            a, b = self(top - base)
            return base + a, base + b

        return sample(pair, inner.domain, cells)


def sample(pair, domain, cells):
    left, right = domain
    if left > right or cells < 1:
        raise ValueError("invalid grid")
    if left == right:
        return Table(domain, (pair(left),))
    step = F(right - left, cells)
    return Table(domain, tuple(pair(left + i * step) for i in range(cells + 1)))


def scan(rows, ranges, terminal, spacing, refine=True):
    """Rows are exact paired scalar functions. The caller proves the ranges."""
    if len(ranges) != len(rows) + 1 or spacing <= 0:
        raise ValueError("invalid grid specification")

    def cells(domain, height):
        base = max(1, ceil(F(domain[1] - domain[0], spacing)))
        return base * (2 ** (height // 2) if refine else 1)

    def compose(left, right, height):
        return left.after(right, cells(right.domain, height))

    leaves = []
    for row, domain, output in zip(rows, ranges[1:], ranges[:-1], strict=True):
        table = sample(row, domain, cells(domain, 0))
        if not all(output[0] <= b - a <= output[1] for a, b in table.values):
            raise ValueError("leaf samples violate the output interval")
        leaves.append(table)
    return sweep(leaves, terminal, compose, Table.difference)
