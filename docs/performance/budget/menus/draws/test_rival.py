"""Check how the fresh-panel rival controls behave on small menus."""

import unittest
from collections import Counter
from fractions import Fraction

from rival import Arm, challenger, compare, root


class RivalTests(unittest.TestCase):
    key = (0, "Lake", 0, 0)

    def inputs(self, offset=0):
        # Slot 3 is in the menu but unvisited. Slots 1 and 2 tie for
        # the highest rival Q. On a sample tie, slot 0 must survive.
        seed = 0x7269_7661_0000_0000 + 1024 + offset
        key = (*self.key[:3], offset)
        row = [
            "rival_root",
            *key,
            seed,
            seed | (1 << 63),
            seed | (1 << 59),
            15,
            7,
            0,
            0,
            5,
            110,
            1,
            2,
            0,
            1,
            0,
            1,
        ]
        yield list(map(str, row))
        for a, q, regret, reward in [(0, 9, 1, 0), (1, 2, 0, 1), (2, 2, 2, 0)]:
            values = [
                "rival_arm",
                *key,
                a,
                q,
                regret,
                reward,
                *([reward, 1 / 3] * 3),
            ]
            yield list(map(str, values))

    def test_equal_cost_and_uniform_expectation(self):
        cost = Counter()
        cases = []
        group, expectation, sample = root(self.inputs(), self.key, cases, cost)
        self.assertEqual(group, "many")
        self.assertEqual(expectation, (1, 0, Fraction(1, 2)))
        self.assertEqual(sample, (1, 0, 1))
        self.assertEqual(cost["unvisited"], 1)
        self.assertEqual(cost["inspected"], 4)
        self.assertEqual(cost["rivals"], 2)
        self.assertEqual(cost["extra_steps"], 32)
        self.assertEqual(cases[0][-4:], [-1, -0.5, -1, -1])

    def unsampled(self, offset):
        rows = list(self.inputs(offset))
        rows[0][15] = rows[0][18] = "1"
        rows[3][8] = "-"
        return root(iter(rows), (*self.key[:3], offset), [], Counter())

    def test_counterfactual_candidate_never_needs_a_draw(self):
        # The same outcomes fit either control, but only offset 1 selects
        # slot 1 as the random challenger and leaves slot 2 unsampled.
        with self.assertRaises(AssertionError):
            self.unsampled(0)
        _, expectation, sample = self.unsampled(1)
        self.assertEqual(expectation, (1, 0, Fraction(1, 2)))
        self.assertEqual(sample, (1, 0, 0))

    def test_reject_short_range_before_selecting_a_random_slot(self):
        self.assertEqual(challenger(iter([0, (1 << 64) - 1]), [0, 2, 3]), 3)
        self.assertEqual(challenger(iter([]), [5]), 5)

    def test_no_other_visit_means_no_call(self):
        row = next(self.inputs())
        row[9] = "1"
        row[14:19] = ["0"] * 5
        costs = Counter()
        group, expected, observed = root(iter([row]), self.key, [], costs)
        self.assertEqual((group, expected, observed), ("none", (1,) * 3, (1,) * 3))
        self.assertEqual(costs["extra_draws"], 0)
        self.assertEqual(costs["unvisited"], 3)

    def test_one_challenger_and_a_baseline_change(self):
        arms = {
            1: Arm(3.0, Fraction(1), 1, Counter({0: 1, 1: 1})),
            5: Arm(2.0, Fraction(0), 1, Counter({1: 1})),
        }
        for f in (1, 5):
            expectation, sample = compare(arms, 1, f, 5, 5, (1, 1, 1))
            self.assertEqual(expectation, (1 if f == 1 else 0.5, 0.5, 0.5))
            self.assertEqual(sample, (1, 1, 1))

    def test_reject_unknown_slots_bad_ties_and_invalid_scores(self):
        for i, j, value in [
            (0, 7, "0"),
            (0, 9, "18"),
            (0, 14, "2"),
            (0, 16, "2"),
            (0, 18, "2"),
            (1, 7, "nan"),
            (2, 6, "inf"),
            (3, 8, "-"),
        ]:
            rows = list(self.inputs())
            rows[i][j] = value
            with (
                self.subTest(row=i, cell=j),
                self.assertRaises((AssertionError, ValueError)),
            ):
                root(iter(rows), self.key, [], Counter())


if __name__ == "__main__":
    unittest.main()
