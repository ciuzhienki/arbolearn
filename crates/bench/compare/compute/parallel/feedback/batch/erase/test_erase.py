"""Small ordered, unordered, and correlated terminal checks. No archived data."""
# usage: python3 -BS test_erase.py

import unittest
from collections import Counter
from fractions import Fraction as F

from estimate import combine, unordered, update
from metrics import by_game, compression, measure, target
from oracle import direct_two, flow
from terminal import moments, ordered
from validate import compare


class Erase(unittest.TestCase):
    def test_uncharged_coordinates_contribute_to_the_error(self):
        ref = target([(1, 1), (1, 3)], 1)
        methods = {"zero": (1, 2, 0, (0.0,), (0.0,))}
        result = dict(measure(ref, (0,), methods))["zero"]
        self.assertEqual(result[:5], (0.125, 0.125, 0.125, 0.0, 0.0))

    def test_thinning_checks_fixed_heavy_and_shared_light_levels(self):
        raw = (3.0, -1.0, -1.0, -1.0)
        self.assertEqual(compression(raw, (3.0, -1.5, -1.5, 0.0)), (1.5, 0.0))
        with self.assertRaisesRegex(ValueError, "light level"):
            compression(raw, (3.0, -1.5, -1.25, 0.0))
        with self.assertRaisesRegex(ValueError, "heavy"):
            compression(raw, (0.0, -1.0, -1.0, -1.0))

    def test_thinning_checks_bracketing_instead_of_nearest_rounding(self):
        import math

        raw = (1.0, -1.0, 1.0, -1.0)
        lower = 4 / 3
        upper = math.nextafter(lower, 2.0)
        for y in (lower, upper):
            self.assertEqual(
                compression(raw, (y, -y, y, 0.0)),
                (4 / 3, 3 * (upper - lower) ** 2 / 4),
            )
        with self.assertRaisesRegex(ValueError, "light level"):
            compression(raw, (lower, -upper, lower, 0.0))

    def test_phase_major_storage_is_grouped_by_game(self):
        groups = by_game(list(range(336)))
        self.assertEqual(len(groups), 112)
        self.assertEqual((groups[0], groups[15], groups[16]), (16, 31, 64))

    def test_dense_substitution_would_be_biased(self):
        c, m, x = {0: 1, 1: 1}, {0: 2, 1: 2}, {0: 1, 1: 2}
        p, w = unordered(2, c, 2, 1, 2, m, x)
        self.assertEqual(p, F(7, 9))
        self.assertEqual(update(2, w, m, x)[0], F(3, 14))
        true = F(1, 6)
        self.assertEqual(p * update(2, w, m, x)[0], true)
        self.assertNotEqual(p * true, true)
        for seq, value in (((0, 1), 13), ((1, 0), 11)):
            p, w = combine(2, c, 2, 1, 2, seq, m, x)
            self.assertEqual(p, F(7, 18))
            self.assertEqual(update(2, w, m, x)[0], F(value, 56))

    def test_multiplicities_given_order_are_not_required(self):
        c = {0: 1, 1: 3}
        p, one, both = moments(5, c, 3, (0, 1))
        a, b = (ordered(5, c, 3, order) for order in ((0, 1), (1, 0)))
        self.assertEqual(a + b, p)
        self.assertNotEqual(a, b)
        self.assertEqual(one[0], F(5, 12))
        self.assertNotEqual(both[0, 1], one[0] * one[1])
        self.assertEqual(both[0, 1], F(1, 3))

    def test_known_prefix_with_unobserved_repeats(self):
        stats = Counter()
        rows = compare(((1, 2, 3), 3, 1, 4, (1, 2, 4), (4, 2, 1)), stats)
        self.assertEqual(stats["biased iid"], 1)
        self.assertEqual(stats["biased uniform"], 1)
        self.assertGreater(rows[0][0], rows[3][0])
        self.assertGreater(rows[0][1], rows[3][1])

    def test_conditioning_order_matters_even_for_two_lists(self):
        c = dict.fromkeys(range(4), 1)
        m = {i: i + 1 for i in c}
        x = {i: 4 - i for i in c}
        order = (3, 2, 1, 0)
        p, edges = direct_two(c, 1, 4, m, x)[order]
        chance, weights = combine(4, c, 2, 1, 4, order, m, x)
        self.assertEqual(chance, p)
        self.assertEqual(chance, F(33237, 1656200))
        self.assertEqual(flow(m, x, edges, 2)[0] / p, F(-199966319, 1093896144))
        self.assertEqual(update(2, weights, m, x)[0], F(-7340613, 40514672))

    def test_no_ordinary_tickets(self):
        c = {1: 17, 9: 13}
        m = {1: 8, 9: 8}
        p, w = combine(31, c, 3, 8, 8, (1, 9), m, m)
        self.assertEqual(p, ordered(31, c, 3, (1, 9)))
        self.assertEqual(sum(w.values()), 6)
        self.assertEqual(update(3, w, m, m), {1: 0, 9: 0})


if __name__ == "__main__":
    unittest.main()
