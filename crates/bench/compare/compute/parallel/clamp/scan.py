"""Exact clipped affine transfers and a balanced scan of future inputs."""

from fractions import Fraction as F
from itertools import combinations, pairwise
from typing import NamedTuple


class Clip(NamedTuple):
    slope: F
    shift: F
    low: F | None = None
    high: F | None = None

    def __call__(self, x):
        y = self.slope * x + self.shift
        if self.low is not None and y < self.low:
            return self.low
        if self.high is not None and y > self.high:
            return self.high
        return y

    def after(self, inner):
        """Compose in chronological order, with the later time on the right."""
        if self.slope == 0 or inner.slope == 0:
            return Clip(F(0), self(inner(0)))
        left, right = inner.low, inner.high
        if self.slope < 0:
            left, right = right, left
        lo = self.low if left is None else self(left)
        hi = self.high if right is None else self(right)
        if lo is not None and lo == hi:
            return Clip(F(0), lo)
        return Clip(
            self.slope * inner.slope,
            self.slope * inner.shift + self.shift,
            lo,
            hi,
        )


def envelope(rows):
    """Recognize the difference of two maxima of (slope, intercept) lines."""
    if len(rows) != 2 or not all(rows):
        raise ValueError("need two nonempty action rows")
    cuts = {
        F(v - u, a - b)
        for row in rows
        for (a, u), (b, v) in combinations(row, 2)
        if a != b
    }
    bounds = [None, *sorted(cuts), None]
    pieces = []
    for left, right in pairwise(bounds):
        if left is None:
            x = 0 if right is None else right - 1
        else:
            x = left + 1 if right is None else (left + right) / 2
        (a, u), (b, v) = [max(row, key=lambda r: r[0] * x + r[1]) for row in rows]
        pieces.append((b - a, v - u))
    active = [i for i, (slope, _) in enumerate(pieces) if slope]
    if not active:
        return Clip(F(0), pieces[0][1])
    start, end = active[0], active[-1] + 1
    if any(line != pieces[start] for line in pieces[start:end]):
        raise ValueError("more than one varying segment")
    a, b = pieces[start]
    left, right = bounds[start], bounds[end]
    if a < 0:
        left, right = right, left
    return Clip(
        a,
        b,
        None if left is None else a * left + b,
        None if right is None else a * right + b,
    )


def suffix(steps, terminal, compose, apply):
    """Return every state including the terminal, and counts for both phases."""
    size = len(steps)
    if not size or size & (size - 1):
        raise ValueError("the balanced reference requires a power of two")
    levels = []
    compositions = applications = 0
    while len(steps) > 1:
        levels.append(steps)
        if len(steps) == 2:
            break
        steps = [compose(l, r) for l, r in zip(steps[::2], steps[1::2], strict=True)]
        compositions += len(steps)
    inputs = [terminal]
    for level in reversed(levels):
        children = []
        for right, end in zip(level[1::2], inputs, strict=True):
            children.extend((apply(right, end), end))
        applications += len(inputs)
        inputs = children
    original = levels[0] if levels else steps
    first = apply(original[0], inputs[0])
    return [first, *inputs], (compositions, applications + 1)


def scan(steps, terminal):
    return suffix(steps, terminal, Clip.after, Clip.__call__)
