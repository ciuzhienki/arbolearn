"""Small offline checks independent of the Rust worker and experiment records."""
# usage: python3 -BS test_batch.py

import unittest
from fractions import Fraction as F

import check_order
import law
import verify
from ordered import interval, kernel, separated, weights
from scan import paired


class Requests(unittest.TestCase):
    def test_ignoring_the_terminal_histogram_biases_the_result(self):
        verify.ablate()

    def test_both_mixing_shortcuts_are_biased(self):
        binary = (1, 1), 2, 2, 8, (2, 2), (2, 5)
        _, _, wrong = check_order.check(binary, None)
        self.assertEqual(wrong["drop"], [-F(3, 7168), F(3, 7168)])
        three = (1, 2, 3), 2, 2, 8, (2, 5, 8), (8, 5, 2)
        _, _, ratio, _ = verify.check(three)
        self.assertLess(ratio, 1)
        _, _, wrong = check_order.check(three, None)
        self.assertEqual(wrong["switch"][1], F(197, 27951000))

    def test_empty_groups_and_unobserved_mass(self):
        ends = (4, 4, 3, 4, 3, 3)
        record = ends, ((), (), (9,), (), (7,), ())
        counts = {4: 5, 3: 1, 7: 4, 9: 2}
        m, x = {4: 3, 3: 8, 7: 5, 9: 4}, {4: 8, 3: 1, 7: 1, 9: 3}
        params = 122, counts, 1, 8, record, m, x
        probability, direct, _ = paired(*params)
        self.assertTrue(0 < probability < 1)
        action = weights(*params)
        for i in counts:
            col = action({j: F(i == j) for j in counts})
            row = action({j: F(i == j) for j in counts}, reverse=True)
            for j in counts:
                if i != j:
                    self.assertEqual(direct[j, i], col[j])
                    self.assertEqual(direct[i, j], row[j])
        r = {i: F(x[i], m[i]) for i in counts}
        g = separated(r, len(ends), action)
        self.assertEqual(sum(g.values()), 0)
        self.assertEqual(set(g), set(counts))
        self.assertTrue(any(g.values()))

    def test_intervals_and_ties(self):
        high = verify.MAX
        values = (F(1, high), F(high - 1, high), F(1), F(high, high - 1), F(high))
        self.assertEqual(
            [interval(v) for v in values], [F(1, 2**64), F(1, 2), 1, 1, 2**63]
        )
        for i in values:
            for j in values:
                self.assertEqual(j * kernel(i, j) - i * kernel(j, i), j - i)
                w = (j - i) / (j + i)
                self.assertLessEqual(64 * abs(kernel(i, j) - w), w**2)

    def test_feature_moments(self):
        low, mid, high = F(1, 9), F(3, 5), F(1)
        law.check((11, 1, 2), (low, mid, high), (high, mid, low))


if __name__ == "__main__":
    unittest.main()
