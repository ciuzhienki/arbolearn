"""Independent edge cases for the shifted skill study."""

import unittest

from paired import Comparison, outcomes
from policies import check_menu, decode, forward


class PolicyTests(unittest.TestCase):
    def test_late_failure_and_return_of_control(self):
        inner = "-" * 24 + "11" + "-" * 11
        choice = "3" * 24 + "4" + "3" * 12
        self.assertEqual(forward(1 / 3, inner, choice, [24], 1)[2], 0)
        self.assertAlmostEqual(forward(1 / 3, inner, choice, [24], 2)[2], 1 / 9)
        self.assertAlmostEqual(
            forward(1 / 3, inner, choice.replace("3", "0"), [24], 2)[2], 2 / 9
        )

    def test_release_after_twelve_even_when_another_key_is_known(self):
        # From state 24 the option moves up twice then waits at the top.
        # The policy can move down on step 13 and fall on step 16.
        inner = "0" * 37
        outer = list("2" * 37)
        outer[24] = "4"
        outer[0] = "1"
        self.assertEqual(forward(1.0, inner, outer, [24], 15), (-15, 0, 0))
        self.assertEqual(forward(1.0, inner, outer, [24], 16), (-115, 0, 1))

    def test_reset_loops_pay_each_fall_but_count_failure_once(self):
        self.assertEqual(forward(1.0, "-" * 37, "1" * 37, [36]), (-6400, 0, 1))
        self.assertEqual(forward(1.0, "-" * 37, "2" * 37, [35]), (-1, 1, 0))

    def test_mixed_source_actions_need_a_richer_correspondence(self):
        with self.assertRaisesRegex(ValueError, "one direction"):
            check_menu(1, "12" + "-" * 35)

    def test_malformed_choices_and_accounting(self):
        record = ["0", "3" * 37, "-64", "0", "0", "-64", "0", "0"]
        for index, bad in [(1, "4" * 37), (2, "nan"), (6, "1.2"), (0, "1"), (5, "-1")]:
            copy = record.copy()
            copy[index] = bad
            with self.assertRaises(ValueError):
                decode(copy, 0, "-" * 37, 1.0, 96, "full", True)

    def test_pairs_and_histories_have_distinct_denominators(self):
        stats = Comparison()
        for history, sign in [(1, 1), (2, -1)]:
            for _ in range(3):
                stats.add(
                    history,
                    (8, 90, 300),
                    0,
                    [56 * sign] * 9,
                    [0] * 9,
                    outcomes([sign] * 56),
                )
        summary = stats.summary()
        self.assertEqual(summary[:8], (2, 336, 168, 0, 168, 1, 0, 1))
        self.assertEqual(summary[-12:-10], (0, 1))


if __name__ == "__main__":
    unittest.main()
