"""Small exhaustive comparisons independent of the fitted panels."""

import math
import unittest
from collections import Counter
from fractions import Fraction
from itertools import product

from check import PRIZE, distribution, effects, events, law, root


class DistributionTests(unittest.TestCase):
    def test_ordered_draws_and_cancellation(self):
        values = [2.0**60, 1.0, -(2.0**60)]
        expected = Counter()
        for sample in product([*values, 1.0], repeat=3):
            expected[float(sum(map(Fraction, sample)) / 3)] += 1
        actual = distribution(values, [0.25, 0.5, 0.25], 3)
        self.assertEqual(expected, actual)
        self.assertEqual(actual[1 / 3], 12)

    def test_reported_binary64_means_define_ties(self):
        high = math.nextafter(1.0, 2)
        left = distribution([1, 1], [0.25, 0.75], 2)
        right = distribution([1, high], [0.5, 0.5], 2)
        self.assertEqual(events(left, right), (Fraction(1, 4), Fraction(3, 4)))
        self.assertEqual(events(right, left), (0, Fraction(3, 4)))

    def test_equal_contracts(self):
        means = distribution([0, PRIZE], [0.5, 0.5])
        tie = Fraction(math.comb(32, 16), 2**32)
        self.assertEqual(events(means, means), ((1 - tie) / 2, tie))
        self.assertEqual(len(means), 17)

    def test_strict_comparison_with_multiple_shared_means(self):
        left = {-1: 5, 0: 2, 1: 3, 2: 1}
        right = {-2: 9, -1: 1, 0: 2, 2: 4, 4: 3}
        totals = Counter()
        for a, b in product(left, right):
            totals[(b > a) - (b < a)] += left[a] * right[b]
        self.assertEqual(
            events(left, right),
            tuple(Fraction(totals[i], sum(totals.values())) for i in (1, 0)),
        )

    def test_exact_bernoulli_complement(self):
        key = (0, "Contracts", 1, 2)
        rate = 2.0**-56
        row = ["draw_law", *key, 5, 16, 0, 0, 1, 1, PRIZE, rate, 0]
        arm = law(list(map(str, row)), key, 5)
        self.assertEqual(arm.critic, Fraction(rate) * Fraction(PRIZE))
        self.assertEqual(arm.model, 0)
        self.assertEqual(arm.means[0], (2**56 - 1) ** 16)

    def test_sampling_can_repair_an_incorrect_ranking(self):
        switch = Fraction(1, 4)
        change = effects(0, 1, False, False, True, switch, Fraction(1, 8))
        self.assertEqual(change["sampling"], -Fraction(3, 4))
        self.assertEqual(change["continuation"], 1)
        self.assertEqual(change["primary"], -Fraction(7, 4))
        self.assertEqual(change["model"], -1)
        self.assertEqual(change["tie_to_full"], Fraction(1, 8))
        near = effects(1, 0, True, True, True, 1 - Fraction(1, 2**160), 0)
        self.assertEqual(near["sampling"], Fraction(1, 2**160))


class ReplayTests(unittest.TestCase):
    key = (0, "Lake", 0, 0)

    def rows(self):
        fit = 0x6472_6177_0000_0000
        seed = fit + 1024
        yield list(
            map(
                str,
                [
                    "draw_root",
                    *self.key,
                    fit,
                    seed,
                    seed | (1 << 63),
                    2,
                    8,
                    5,
                    128,
                    80,
                    0,
                    1,
                    1,
                    0.5,
                    0,
                ],
            )
        )
        for action in [0, 1]:
            row = ["draw_law", *self.key, action, 16, action]
            for p in (1, 0, 0):
                row.extend([action, 1 / 3, p])
            yield list(map(str, row))

    def test_replay_no_sampling_on_agreement(self):
        work = Counter()
        cases = []
        result = root(self.rows(), self.key, cases, work)
        self.assertEqual(result["vs_prefix"], -0.5)
        self.assertEqual(work["draws"], 32)
        row = next(self.rows())
        row[8:] = ["1", "0", "0", "0", "0", "2", "2", "2", "0.25", "0.25"]
        result = root(iter([row]), self.key, cases, work)
        self.assertEqual(result["pair"], 0.25)
        self.assertEqual(result["primary"], 0)
        self.assertEqual(work["draws"], 32)
        self.assertEqual(len(cases), 1)
        self.assertEqual(work["singleton", "floor"], 0.25)
        self.assertEqual(work["changed", "floor"], 0)

    def test_reject_stale_or_impossible_inputs(self):
        for line, field, value in [
            (0, 6, "123"),
            (0, 15, "0"),
            (0, 16, "-1"),
            (1, 5, "1"),
            (1, 6, "8"),
            (1, 7, "0.25"),
            (1, 8, "inf"),
            (1, 9, "0.5"),
            (1, 10, "0.75"),
        ]:
            rows = list(self.rows())
            rows[line][field] = value
            with (
                self.subTest(line=line, field=field),
                self.assertRaises(AssertionError),
            ):
                root(iter(rows), self.key, [], Counter())


if __name__ == "__main__":
    unittest.main()
