"""Exact two-coordinate transfers for hard two-state planning.

Rows contain (probability of state one, reward) pairs in action order.
Active difference slopes must have one weak sign within a layer.
The sign may change between layers.

This serial reference coalesces pieces and uses binary search on descent.
See proof.md for the costs and the parallel alternative with child indices.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import chain
from typing import NamedTuple


class Line(NamedTuple):
    slope: F
    shift: F

    def __call__(self, x):
        return self.slope * x + self.shift


class Piece(NamedTuple):
    base: Line
    delta: Line

    def after(self, inner):
        # (b, x) -> (b + B(x), D(x)). Carry the full common offset.
        a, c = inner.base
        m, z = inner.delta
        return Piece(
            Line(a + self.base.slope * m, c + self.base(z)),
            Line(self.delta.slope * m, self.delta(z)),
        )


@dataclass
class Work:
    """Count affine pieces, cursor tests, and evaluation costs.

    Probes count outer knot tests. Emitted counts pairs before coalescing.
    Retained counts leaf and internal pieces once, excluding carry references.
    Comparisons count binary searches only. Action readout scores each slot.
    """

    slots: int = 0
    leaf_knots: int = 0
    merges: int = 0
    probes: int = 0
    emitted: int = 0
    retained: int = 0
    peak_bits: int = 0
    lookups: int = 0
    comparisons: int = 0


class Block(NamedTuple):
    knots: tuple
    pieces: tuple
    direction: int

    def apply(self, terminal, work=None):
        """Right-biased lookup. Both adjacent pieces agree at a knot."""
        b, other = map(F, terminal)
        x = other - b
        i, j = 0, len(self.knots)
        if work is not None:
            work.lookups += 1
        while i < j:
            if work is not None:
                work.comparisons += 1
            k = (i + j) // 2
            if x < self.knots[k]:
                j = k
            else:
                i = k + 1
        base, delta = self.pieces[i]
        value = b + base(x)
        return value, value + delta(x)


def canonical(segments, work):
    """Keep changes of either coordinate. Flat differences can hide base knots."""
    knots, pieces = [], []
    direction = 0
    previous = None
    for left, part in segments:
        if not pieces:
            if left is not None:
                raise ValueError("missing left tail")
        else:
            if left is None or (previous is not None and left <= previous):
                raise ValueError("knots must strictly increase")
            previous = left
            prior = pieces[-1]
            if prior == part:
                continue
            if (prior.base(left), prior.delta(left)) != (
                part.base(left),
                part.delta(left),
            ):
                raise ValueError("discontinuous transfer")
        m = part.delta.slope
        if m:
            sign = 1 if m > 0 else -1
            if direction and direction != sign:
                raise ValueError("the difference changes direction within a layer")
            direction = sign
        if pieces:
            knots.append(left)
        pieces.append(part)
    if not pieces:
        raise ValueError("empty transfer")
    work.retained += len(pieces)
    # Diagnostic only. Excludes transient products inside rational operations.
    numbers = chain(knots, (n for p in pieces for line in p for n in line))
    for n in numbers:
        work.peak_bits = max(
            work.peak_bits, n.numerator.bit_length(), n.denominator.bit_length()
        )
    return Block(tuple(knots), tuple(pieces), direction)


def hull(row):
    """Upper envelope, dropping dominated slopes and zero-length pieces."""
    knots, lines = [], []
    for line in sorted(row, key=lambda a: (a.slope, -a.shift)):
        if lines and line.slope == lines[-1].slope:
            continue
        while lines:
            last = lines[-1]
            x = (last.shift - line.shift) / (line.slope - last.slope)
            if not knots or x > knots[-1]:
                knots.append(x)
                break
            lines.pop()
            knots.pop()
        lines.append(line)
    return knots, lines


def leaf(rows):
    (a, left), (b, right) = map(hull, rows)
    i = j = 0
    start = None
    while True:
        u, v = left[i], right[j]
        yield start, Piece(u, Line(v.slope - u.slope, v.shift - u.shift))
        if i == len(a) and j == len(b):
            break
        if j == len(b) or (i < len(a) and a[i] < b[j]):
            start = a[i]
        else:
            start = b[j]
        if i < len(a) and a[i] == start:
            i += 1
        if j < len(b) and b[j] == start:
            j += 1


def pullback(outer, inner, work):
    """Move right in x. Visit outer knots in the order reached by inner D."""
    sign = -1 if inner.direction < 0 else 1
    order = reversed if sign < 0 else iter
    target = order(outer.knots)
    branches = order(outer.pieces)
    knot, g = next(target, None), next(branches)
    start = None
    for f, end in zip(inner.pieces, chain(inner.knots, (None,)), strict=True):
        m, z = f.delta
        while knot is not None:
            work.probes += 1
            if m == 0:
                # At a flat tie both branches give the same value.
                if sign * (z - knot) < 0:
                    break
            else:
                cut = (knot - z) / m
                if end is not None and cut >= end:
                    break
                # Skip knots at or behind the start to avoid empty pieces.
                if start is None or cut > start:
                    work.emitted += 1
                    yield start, g.after(f)
                    start = cut
            knot, g = next(target, None), next(branches)
        work.emitted += 1
        yield start, g.after(f)
        start = end


def compose(outer, inner, work=None):
    """The earlier block acts on the result of the later block."""
    if work is None:
        work = Work()
    work.merges += 1
    return canonical(pullback(outer, inner, work), work)


class Trace(NamedTuple):
    root: Block
    values: list
    actions: list
    work: Work


def actions_at(row, x):
    # Resolve ties with original slots, including actions exposed only at a knot.
    return max(range(len(row)), key=lambda i: row[i](x))


def scan(layers, terminal=(0, 0)):
    """Return every optimal value, each first maximizing slot, and the root map.

    Fraction rejects nonfinite inputs and preserves the exact binary float value.
    """
    lo, hi = map(F, terminal)
    rows = []
    level = []
    work = Work()
    for layer in layers:
        pair = tuple(tuple(Line(F(q), F(r)) for q, r in state) for state in layer)
        if len(pair) != 2 or not all(pair):
            raise ValueError("two nonempty action rows required")
        if any(not 0 <= q <= 1 for row in pair for q, _ in row):
            raise ValueError("invalid transition probability")
        rows.append(pair)
        work.slots += sum(map(len, pair))
        block = canonical(leaf(pair), work)
        work.leaf_knots += len(block.knots)
        level.append(block)
    if not rows:
        raise ValueError("empty chain")
    levels = []
    while len(level) > 1:
        levels.append(level)
        level = [
            compose(level[i], level[i + 1], work) if i + 1 < len(level) else level[i]
            for i in range(0, len(level), 2)
        ]
    root = level[0]
    ends = [(lo, hi)]
    first = root.apply(ends[0], work)
    for level in reversed(levels):
        # The right subtree gives its left sibling the middle value pair.
        children = []
        for index, end in enumerate(ends):
            if 2 * index + 1 < len(level):
                children.append(level[2 * index + 1].apply(end, work))
            children.append(end)
        ends = children
    choices = [
        tuple(actions_at(row, hi - lo) for row in pair)
        for pair, (lo, hi) in zip(rows, ends, strict=True)
    ]
    return Trace(root, [first, *ends], choices, work)
