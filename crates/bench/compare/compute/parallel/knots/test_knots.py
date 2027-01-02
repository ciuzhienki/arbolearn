"""Full-vector Bellman checks and synthetic exact work counts."""

import sys
import unittest
from fractions import Fraction as F
from itertools import pairwise, product

from reference import Line, Piece, Work, canonical, compose, scan

HALF = F(1, 2)
ZERO = ((0, 0),)
FLAT = (((0, 0), (HALF, 0)), ((HALF, 0), (1, -1)))
PARALLEL = (((0, 0), (1, 0)), ((1, 2), (0, 2)))
CROSS = (ZERO, ((0, 0), (F(1, 4), F(1, 4)), (HALF, F(1, 4)), (1, F(-1, 4))))
TIED = (((HALF, 0), (0, 0), (1, 0), (1, 0)), ((1, 0), (1, 0)))
LAYERS = (FLAT, FLAT[::-1], PARALLEL, CROSS, CROSS[::-1], TIED)


def serial(layers, terminal):
    """Independently evaluate all original actions on two absolute values."""
    values = [tuple(map(F, terminal))]
    choices = []
    for layer in reversed(layers):
        a, b = values[-1]
        scores = [[r + (1 - q) * a + q * b for q, r in row] for row in layer]
        values.append(tuple(map(max, scores)))
        choices.append(tuple(row.index(max(row)) for row in scores))
    return values[::-1], choices[::-1]


def points(root):
    knots = root.knots
    if not knots:
        return (F(-5), F(0), F(7))
    return (
        knots[0] - 1,
        *knots,
        *((x + y) / 2 for x, y in pairwise(knots)),
        knots[-1] + 1,
    )


def growing(h):
    # Both knots at 1 and 2 enter (-1, 1) forever, even with sign reversals.
    pair = (
        ((F(1, 8), 0),),
        ((F(3, 8), 0), (F(5, 8), -F(1, 4)), (F(7, 8), -F(3, 4))),
    )
    return [pair if t % 3 == 1 else pair[::-1] for t in range(h)]


def measure(h):
    layers = growing(h)
    terminal = F(-2, 3), F(7, 3)
    result = scan(layers, terminal)
    if (result.values, result.actions) != serial(layers, terminal):
        raise ArithmeticError("full Bellman comparison failed")
    return result


class ExactTests(unittest.TestCase):
    def check_chain(self, layers, terminal):
        result = scan(layers, terminal)
        self.assertEqual((result.values, result.actions), serial(layers, terminal))
        block = result.root
        self.assertLessEqual(len(block.knots), result.work.leaf_knots)
        self.assertTrue(all(a < b for a, b in pairwise(block.knots)))
        self.assertEqual(len(block.pieces), len(block.knots) + 1)
        for x, (p, q) in zip(block.knots, pairwise(block.pieces), strict=True):
            self.assertNotEqual(p, q)
            self.assertEqual((p.base(x), p.delta(x)), (q.base(x), q.delta(x)))
        return result

    def test_preimages_and_ties(self):
        for layers in product(LAYERS, repeat=2):
            root = scan(layers).root
            for x in points(root):
                terminal = F(-7, 3), x - F(7, 3)
                actual = self.check_chain(layers, terminal)
                self.assertEqual(root.apply(terminal), actual.values[0])
        # Index zero wins only at the common crossing, even if discarded by the hull.
        self.assertEqual(scan([TIED], (5, 5)).actions, [(0, 0)])
        for layer in (FLAT, FLAT[::-1]):
            self.assertEqual(scan([CROSS, layer]).root.knots, (-2, 0, 2, 4))

    def test_offset_knots_survive_constant_difference(self):
        block = scan([PARALLEL]).root
        self.assertEqual((block.direction, block.knots), (0, (0,)))
        self.assertEqual(block.apply((-3, 4)), (4, 6))
        merged = self.check_chain([CROSS, PARALLEL], (7, -1))
        self.assertEqual(merged.root.knots, (0,))

    def test_associativity_and_uneven_levels(self):
        blocks = [scan([layer]).root for layer in LAYERS]
        for a, b, c in product(blocks, repeat=3):
            self.assertEqual(compose(compose(a, b), c), compose(a, compose(b, c)))
        for n in (1, 3, 5, 7, 9, 13, 23):
            for offset in range(len(LAYERS)):
                layers = [LAYERS[(i + offset) % len(LAYERS)] for i in range(n)]
                self.check_chain(layers, (F(3, 5), F(-2, 7)))

    def test_parallel_and_overlapping_slopes(self):
        # Slopes overlap, but the active differences share one sign.
        pair = (
            ((0, 0), (HALF, 0), (HALF, -9)),
            ((F(1, 4), 0), (F(3, 4), 0)),
        )
        root = self.check_chain([pair], (4, 5)).root
        self.assertEqual(root.direction, 1)
        self.assertEqual(root.knots, (0,))
        for x in range(-4, 5):
            self.assertEqual(root.apply((0, x)), serial([pair], (0, x))[0][0])

    def test_many_unsorted_rational_slopes(self):
        # Strictly concave intercepts expose every slope on the envelope.
        # Insert a dominated slope and retain a tied copy of the first action.
        def row(indices):
            active = tuple((F(i, 17), -F(i * i, 155)) for i in indices)
            return (*active, (F(sum(indices), 17 * len(indices)), -7), active[0])

        a = row((3, 1, 7, 2, 6))
        b = row((13, 8, 17, 11, 9, 14))
        layers = [(b, a), (a, b), (b, a)]
        root = scan(layers).root
        self.assertEqual(len(scan([(a, b)]).root.knots), 9)
        for x in points(root):
            self.check_chain(layers, (F(-9, 17), F(-9, 17) + x))

    def test_nearly_flat_inverse(self):
        epsilon = F(1, 1 << 512)
        inner = (ZERO, ((epsilon, 0),))
        for offset, expected in ((0, 0), (epsilon, 1)):
            outer = (ZERO, ((0, 0), (1, -offset)))
            result = self.check_chain([outer, inner], (0, 1))
            self.assertEqual(result.root.knots, (expected,))
            self.assertEqual(result.actions[0][1], 1 - expected)

    def test_invalid_segments(self):
        zero = Line(F(0), F(0))
        step = Line(F(0), F(1))
        a = Piece(zero, zero)
        for segments in (
            [],
            [(F(0), a)],
            [(None, a), (F(0), Piece(step, zero))],
            [(None, a), (F(0), Piece(zero, step))],
            [(None, a), (F(1), a), (F(1), a)],
            [(None, a), (F(1), a), (F(0), a)],
        ):
            with self.assertRaises(ValueError):
                canonical(segments, Work())

    def test_invalid(self):
        folded = (((0, 0), (1, 0)), ((HALF, 0),))
        for layers in ([], [(ZERO,)], [((), ZERO)], [(ZERO, ((2, 0),))], [folded]):
            with self.assertRaises(ValueError):
                scan(layers)

        for number in (float("nan"), float("inf"), -float("inf")):
            for q, r in ((number, 0), (0, number)):
                with self.assertRaises((ValueError, OverflowError)):
                    scan([(ZERO, ((q, r),))])
            with self.assertRaises((ValueError, OverflowError)):
                scan([FLAT], (0, number))

    def test_work(self):
        for h in [*(1 << k for k in range(8)), 3, 5, 13, 23]:
            k = (h - 1).bit_length()
            result = measure(h)
            w = result.work
            self.assertEqual(len(result.root.knots), 2 * h)
            self.assertEqual((w.slots, w.leaf_knots), (4 * h, 2 * h))
            self.assertEqual((w.merges, w.lookups), (h - 1, h))
            # Count the layers covered by an actual merge at each level.
            covered = 0
            for j in range(k):
                tail = h % (2 << j)
                covered += h - tail if tail <= 1 << j else h
            self.assertEqual(w.emitted, 2 * covered + h - 1)
            self.assertEqual(w.retained, w.emitted + 3 * h)
            self.assertLessEqual(w.probes, 2 * h * k)
            self.assertLessEqual(w.comparisons, h * (k + 2))


if __name__ == "__main__":
    if sys.argv[1:] == ["--work"]:
        print(
            "H",
            "root_knots",
            "slots",
            "leaf_knots",
            "merges",
            "probes",
            "emitted",
            "retained",
            "peak_bits",
            "lookups",
            "comparisons",
            sep="\t",
        )
        for exponent in range(8):
            h = 1 << exponent
            row = measure(h)
            print(h, len(row.root.knots), *vars(row.work).values(), sep="\t")
    else:
        unittest.main()
