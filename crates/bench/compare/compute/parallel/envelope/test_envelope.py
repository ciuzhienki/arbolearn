"""Check the fixed-tree bounds without positions, training, or archives."""

import unittest
from fractions import Fraction as F
from itertools import product

from envelope import Edge, Node, credit_bounds, modes, score_bounds, tree_modes


def point_modes(weights, q):
    """Compare every pair at the unique mass root, without solving for the root."""

    p = [F(w, sum(weights)) for w in weights]

    def beats(i, j):
        slope = p[i] - p[j]
        if not slope:
            return q[i] >= q[j]
        crossing = (p[i] * q[j] - p[j] * q[i]) / slope
        if crossing <= max(q):
            return slope > 0
        mass = sum(w / (crossing - x) for w, x in zip(p, q, strict=True))
        return slope * (mass - 1) >= 0

    return tuple(i for i in range(len(q)) if all(beats(i, j) for j in range(len(q))))


class Envelope(unittest.TestCase):
    def test_exact_points(self):
        # Construct Q from every pair of small positive prior and posterior rows, taking u = 0.
        for n in range(1, 4):
            for prior in product((1, 2, 3), repeat=n):
                for posterior in product((1, 2, 3), repeat=n):
                    q = [
                        -F(a * sum(posterior), b * sum(prior))
                        for a, b in zip(prior, posterior, strict=True)
                    ]
                    expected = tuple(
                        i for i, w in enumerate(posterior) if w == max(posterior)
                    )
                    self.assertEqual(point_modes(prior, q), expected)
                    self.assertEqual(modes(prior, zip(q, q, strict=True)), expected)

    def test_vertices(self):
        for p in product((1, 3), repeat=3):
            for box in product(((-1, 0), (0, 1), (-1, 1), (2, 2)), repeat=3):
                envelope = modes(p, box)
                for vertex in product(*box):
                    self.assertTrue(set(point_modes(p, vertex)).issubset(envelope))

    def test_helper_action(self):
        # Raising a third score can change the order between the two leading actions.
        p = (4, 6, 5)
        low = (F(3, 8), 0, F(-5, 8))
        high = (F(3, 4), 0, F(1, 8))
        self.assertEqual(point_modes(p, low), (0,))
        self.assertEqual(point_modes(p, (low[0], 0, 0)), (1,))
        self.assertEqual(modes(p, zip(low, high, strict=True)), (0, 1))

    def test_interior_witness(self):
        # Only at d = -7/8 can the first action win. At u = 7/8 the masses are (2, 2, 2, 1)/7.
        p = (5, 4, 6, 5)
        q = (0, F(7, 40), F(-7, 40))
        endpoints = F(-15, 8), F(-3, 8)
        self.assertEqual(point_modes(p, (*q, endpoints[0])), (1,))
        self.assertEqual(point_modes(p, (*q, endpoints[1])), (2,))
        self.assertEqual(point_modes(p, (*q, F(-7, 8))), (0, 1, 2))
        self.assertEqual(modes(p, [*zip(q, q, strict=True), endpoints]), (0, 1, 2))

    def test_strict_and_tied(self):
        # The second action needs a gap of 2/3 to tie. An arbitrarily small shortfall rules it out.
        gap = F(2, 3)
        self.assertEqual(modes((2, 1), [(0, 0), (0, gap)]), (0, 1))
        self.assertEqual(modes((2, 1), [(0, 0), (0, gap - F(1, 2**90))]), (0,))
        self.assertEqual(modes((2, 1), [(0, 0), (gap + 1, gap + 2)]), (1,))

    def test_tree(self):
        child = Node(3, 0, (Edge(1, Node(1, 0)), Edge(1, Node(1, 1))))
        root = Node(5, 0, (Edge(1, child), Edge(1, Node(1, F(3, 5)))))
        (lo, hi), fixed = score_bounds(root, 1)

        # Solving the two equal-prior actions in closed form gives the lower endpoint x = 2 (1 + sqrt(2 - sqrt(3))) / 3. The polynomial decreases on this bracket.
        def polynomial(x):
            return (2 - (3 * x / 2 - 1) ** 2) ** 2 - 3

        self.assertTrue(1 < lo < F(5, 4))
        self.assertGreaterEqual(polynomial(lo), 0)
        self.assertLessEqual(polynomial(lo + F(3, 2**64)), 0)
        self.assertEqual(hi, F(4, 3))
        self.assertEqual(fixed, (F(6, 5), F(6, 5)))
        self.assertEqual(tree_modes(root, 1), (0, 1))
        flipped = Node(5, 0, (Edge(1, child, scale=-1), root.edges[1]))
        self.assertEqual(score_bounds(flipped, 1)[0], (-hi, -lo))
        self.assertEqual(tree_modes(flipped, 1), (1,))

    def test_unequal_prior_and_negative_scores(self):
        # With penalty 1/4, u = 0, and posterior (1, 7)/8, G = -1/4. The root multiplier is 2 sqrt(5).
        child = Node(5, -1, (Edge(1, Node(1, F(-1, 2))), Edge(3, Node(3, F(-3, 14)))))
        root = Node(6, 0, (Edge(1, child),))
        ((lo, hi),) = score_bounds(root, F(1, 2))
        e = F(1, 2**64)
        self.assertTrue(lo < hi < 0)
        self.assertTrue((lo + 2 * e) ** 2 < F(16, 5) <= lo**2)
        self.assertTrue(hi**2 <= 5 * F(26, 35) ** 2 < (hi - e) ** 2)

    def test_leaf_credits_and_anchor(self):
        # Only one child. The original prediction retains one vote regardless of the penalty.
        child = Node(4, 2, (Edge(3, Node(3, 6), reward=2, scale=F(1, 2)),))
        root = Node(5, 0, (Edge(1, child),))
        self.assertEqual(score_bounds(root, 1), ((F(17, 2), F(17, 2)),))
        self.assertEqual(tree_modes(root, 1), (0,))

    def test_credit_relaxation(self):
        row = credit_bounds((1, 2, 3, 4, 6))
        self.assertEqual(row[:2], ((0, 0), (0, 0)))
        self.assertEqual(row[2][1], 0)
        self.assertEqual(row[4][1], -row[2][0] * F(5, 6))
        local = -row[4][0] * F(6, 5) - row[3][1]
        for x, square in [
            (-row[2][0], F(32, 9)),
            (-row[3][0], 3),
            (row[3][1], 2),
            (local, F(16, 5)),
        ]:
            self.assertTrue(x > 0 and (x - F(1, 2**64)) ** 2 < square <= x * x)

    def test_alternating_changes(self):
        # A unary parent swaps the direction of change before the root flips it again.
        fork = Node(
            3, 0, (Edge(1, Node(1, 0), scale=-1), Edge(1, Node(1, -1), scale=-1))
        )
        unary = Node(4, 0, (Edge(1, fork, scale=-1),))
        root = Node(8, 0, (Edge(1, fork, scale=-1), Edge(1, unary, scale=-1)))
        (drop, _), (_, rise) = credit_bounds((3, 4))
        (a, b), (x, y) = score_bounds(root, 1)
        self.assertTrue(drop < a - b < 0 < y - x < rise)

    def test_nonmonotone_extrapolation(self):
        # Parameterize exact two-action solutions by their posterior x on the first action.
        p = F(1, 100)

        def row(x):
            u = 1 + p / x
            q = u - (1 - p) / (1 - x)
            s = x * x / p + (1 - x) ** 2 / (1 - p)
            return q, u - 1, u - 1 / s

        self.assertEqual(row(F(1, 10)), (0, F(1, 10), F(11, 20)))
        self.assertEqual(row(F(9, 100)), (F(19, 819), F(1, 9), F(739, 1467)))
        self.assertLess(F(739, 1467), F(11, 20))

    def test_exponential_counterexample(self):
        # With inverse temperature log(2), the inner policy mean can also decrease.
        def value(lo):
            return F(4 * 16 + lo * 2**lo, 16 + 2**lo)

        self.assertLess(value(1), value(0))

    def test_reject_missing_support_and_bad_counts(self):
        for p, box in [
            ((), ()),
            ((0,), ((1, 1),)),
            ((1,), ((2, 1),)),
            ((1, 2), ((1, 2),)),
        ]:
            with self.assertRaises(ValueError):
                modes(p, box)
        for counts in [(), (1, 0), (1.2,), (True,)]:
            with self.assertRaises(ValueError):
                credit_bounds(counts)
        for root in [
            Node(2, 0),
            Node(3, 0, (Edge(1, Node(1, 0)),)),
            Node(2, 0, (Edge(1, Node(1, 0), scale=2),)),
        ]:
            with self.assertRaises(ValueError):
                tree_modes(root, 1)


if __name__ == "__main__":
    unittest.main()
