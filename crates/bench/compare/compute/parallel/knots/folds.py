"""Exact checks of folded transfers and certified adaptive compression."""

from bisect import bisect_right
from fractions import Fraction as F
from itertools import chain, pairwise, product

from reference import Line, leaf
from test_knots import LAYERS, serial


class Shape:
    """Two continuous coordinates with unrestricted difference slopes."""

    def __init__(self, segments):
        self.knots, self.pieces = [], []
        for point, piece in segments:
            if self.pieces:
                prior = self.pieces[-1]
                if prior == piece:
                    continue
                assert not self.knots or point > self.knots[-1]
                assert prior.base(point) == piece.base(point)
                assert prior.delta(point) == piece.delta(point)
                self.knots.append(point)
            self.pieces.append(piece)

    def __call__(self, x):
        base, delta = self.pieces[bisect_right(self.knots, x)]
        return base(x), base(x) + delta(x)


def make(rows):
    return Shape(leaf(tuple(Line(F(q), F(r)) for q, r in row) for row in rows))


class TooMany(Exception):
    pass


def pull(a, b, cap=None):
    cuts, cursor = a.knots, 0
    extras = 0
    start = None
    for part, end in zip(b.pieces, chain(b.knots, (None,)), strict=True):
        m, z = part.delta
        if start is None and m:
            cursor = 0 if m > 0 else len(cuts)
        else:
            y = z if start is None else part.delta(start)
            old = cursor
            while cursor < len(cuts) and (
                y > cuts[cursor] or (y == cuts[cursor] and m >= 0)
            ):
                cursor += 1
            while cursor and (
                y < cuts[cursor - 1] or (y == cuts[cursor - 1] and m < 0)
            ):
                cursor -= 1
            if start is not None:
                assert abs(cursor - old) <= 1
        while m:
            i = cursor if m > 0 else cursor - 1
            if not 0 <= i < len(cuts):
                break
            hit = (cuts[i] - z) / m
            if end is not None and hit >= end:
                break
            assert start is None or hit > start
            extras += 1
            if cap is not None and extras > cap:
                raise TooMany
            yield start, a.pieces[cursor].after(part)
            start = hit
            cursor += 1 if m > 0 else -1
        yield start, a.pieces[cursor].after(part)
        start = end


def join(a, b):
    parts = list(pull(a, b))
    return Shape(parts), len(parts) - len(b.pieces)


def adaptive(query, left, right, radius):
    """Query a convex pair on demand. No explicit intersection list is needed."""
    left, right, radius = map(F, (left, right, radius))
    if left > right or radius <= 0:
        raise ValueError("ordered endpoints and a positive radius required")
    points = [(left, query(left))]
    if left == right:
        return points
    pending = [(left, right, points[0][1], query(right))]
    while pending:
        a, b, u, v = pending.pop()
        m = (a + b) / 2
        w = query(m)
        loss = max(x + y - 2 * z for x, y, z in zip(u, v, w, strict=True))
        slope = (v[1] - u[1] - v[0] + u[0]) / (b - a)
        if b - a <= radius or loss <= (1 - abs(slope)) * radius:
            points.append((b, v))
        else:
            pending.append((m, b, w, v))
            pending.append((a, m, u, w))
    return points


def shifted(exact, points, radius):
    # Test all polygon vertices, including true inputs outside the chord.
    if len(points) == 1:
        y, (u, v) = points[0]
        for x in [*exact.knots, y - radius, y + radius]:
            if abs(x - y) <= radius:
                p, q = exact(x)
                assert abs((q - p) - (v - u)) <= radius
        return
    for (a, u), (b, v) in pairwise(points):
        xs = [*exact.knots, a - radius, a + radius, b - radius, b + radius]
        for x in xs:
            p, q = exact(x)
            for y in (max(a, x - radius), min(b, x + radius)):
                if a <= y <= b and abs(x - y) <= radius:
                    approx = ((b - y) * (u[1] - u[0]) + (y - a) * (v[1] - v[0])) / (
                        b - a
                    )
                    assert abs(q - p - approx) <= radius


def sparse():
    layer = (
        ((F(1, 8), 0), (F(7, 8), 0)),
        ((F(5, 8), 1), (F(7, 8), F(1, 2))),
    )
    block = make(layer)
    for j in range(7):
        h = 1 << j
        assert block.knots == sorted([2, *(2 - (2 << i) for i in range(h))])
        for x in [*block.knots, -5, F(3, 2), 5]:
            assert block(x) == serial([layer] * h, (0, x))[0][0]
        if j < 6:
            block, count = join(block, block)
            assert count == h


def tabulate(layers, radius):
    """For the dense example, every layer preserves the interval [-1, 1]."""
    if len(layers) == 1:

        def source(x):
            return serial(layers, (0, x))[0][0]
    else:
        half = len(layers) // 2
        outer = tabulate(layers[:half], radius)
        inner = tabulate(layers[half:], radius)

        def source(x):
            b, v = interpolate(inner, x)
            u, w = interpolate(outer, v - b)
            return b + u, b + w

    points = adaptive(source, F(-1), F(1), radius)
    assert all(-1 <= v - b <= 1 for _, (b, v) in points)
    return points


def interpolate(points, x):
    assert points[0][0] <= x <= points[-1][0]
    if len(points) == 1:
        return points[0][1]
    i = min(len(points) - 1, bisect_right(points, x, key=lambda p: p[0]))
    a, u = points[i - 1]
    b, v = points[i]
    return tuple(
        ((b - x) * p + (x - a) * q) / (b - a) for p, q in zip(u, v, strict=True)
    )


def mixtures():
    fold = (((0, 0), (1, 0)), ((F(1, 2), 0),))
    choices = (*LAYERS, fold, fold[::-1])
    for a, b, c in product(choices, repeat=3):
        left, middle, right = map(make, (a, b, c))
        x, _ = join(left, join(middle, right)[0])
        y, _ = join(join(left, middle)[0], right)
        assert x.knots == y.knots and x.pieces == y.pieces
        for t in [*x.knots, -1, 0, 1]:
            assert x(t) == serial([a, b, c], (0, t))[0][0]


def midpoint_checks():
    shape = make((((0, 0), (1, -1)), ((0, 0), (1, -3))))
    queries = []

    def query(x):
        queries.append(x)
        return shape(x)

    for inputs in ((1, 0, 1), (0, 1, 0), (0, 1, -1)):
        try:
            adaptive(query, *inputs)
        except ValueError:
            continue
        raise AssertionError("invalid grid accepted")
    radius = F(1, 4)
    one = adaptive(query, 1, 1, radius)
    assert queries == [1] and interpolate(one, 1) == shape(1)
    shifted(shape, one, radius)
    queries.clear()

    # The difference alone matches its chord at the midpoint but misses both corners.
    coarse = [(F(x), shape(x)) for x in (0, 4)]
    for x, gap in ((2, 0), (1, F(1, 2)), (3, F(1, 2))):
        u, v = shape(x)
        a, b = interpolate(coarse, F(x))
        assert abs((v - u) - (b - a)) == gap

    points = adaptive(query, 0, 4, radius)
    assert {1, 3} <= {x for x, _ in points}
    assert len(set(queries)) == len(queries) == 2 * len(points) - 1
    shifted(shape, points, radius)


def dense():
    unit = F(1)
    chain = []
    for h in range(1, 5):
        layer = (
            ((F(1, 8), 0), (F(1, 2), unit / 8)),
            ((F(5, 16), unit / 8), (F(11, 16), 0)),
        )
        chain.insert(0, layer)
        outer = make(layer)
        if h == 1:
            block = outer
        else:
            try:
                list(pull(outer, block, len(outer.knots)))
            except TooMany:
                pass
            else:
                raise ArithmeticError("unexpectedly met the additive cap")
            block, count = join(outer, block)
            assert count == 2 * 3 ** (h - 1)
        unit /= 16
        assert len(block.knots) == 3**h - 1
        for x in [*block.knots, -1, 0, 1]:
            assert block(x) == serial(chain, (0, x))[0][0]
        radius = F(1, 256)
        # Use direct serial queries for the approximation, never exact knots.
        points = adaptive(
            lambda x, rows=chain: serial(rows, (0, x))[0][0], F(-1), F(1), radius
        )
        shifted(block, points, radius)
        recursive = tabulate(chain, radius)
        height = 1 + (h - 1).bit_length()
        shifted(block, recursive, height * radius)
        for x in [*block.knots, *(p[0] for p in recursive)]:
            for a, b in zip(block(x), interpolate(recursive, x), strict=True):
                assert 0 <= b - a <= (2 * h - 1) * radius
        print(h, len(block.pieces), len(points) - 1, len(recursive) - 1, sep="\t")


if __name__ == "__main__":
    sparse()
    mixtures()
    midpoint_checks()
    print("layers", "exact_pieces", "direct_cells", "recursive_cells", sep="\t")
    dense()
