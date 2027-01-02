"""Synthetic block contrasts for the blind endplay intervals."""

import unittest
from itertools import islice, repeat
from unittest.mock import patch

if __package__:
    from . import intervals
else:
    import intervals


class Intervals(unittest.TestCase):
    def test_nearest_rank_in_the_upper_tail(self):
        values = [2] * 166 + [1] + [0] * 19_832
        self.assertEqual(intervals.REPLICATES, len(values))
        self.assertEqual(intervals._bound(values), 1)

    def test_fixed_streams_and_rejection(self):
        def first(domain, n):
            return tuple(islice(intervals._indices(123, domain, n), 6))

        self.assertEqual(first("quality", 64), (7, 30, 45, 30, 36, 61))
        self.assertEqual(first("latency", 256), (0, 12, 249, 121, 243, 11))
        # Almost half of all words must be rejected for this synthetic size.
        self.assertEqual(
            first("quality", 2**31 + 1),
            (80549959, 418447454, 1482336045, 1444552478, 310850590, 157739302),
        )

    def test_single_block_preserves_sign_and_ratio(self):
        result = intervals.upper(0, 32, [-0.125], [0.0], [(4, 5)])
        self.assertEqual(result, (-0.125, 0.0, 0.8))

    def test_throughput_reuses_both_quality_indices(self):
        picks = repeat((1, 1, 0), intervals.REPLICATES)
        with patch.object(intervals, "_samples", return_value=picks) as samples:
            result = intervals.upper(
                42, 32, [0, -1, 1], [0, 0.5, 0.125], [(1, 3), (4, 5), (100, 1)]
            )
        samples.assert_called_once_with(42, "quality", 3)
        self.assertEqual(result, (-2 / 3, 1 / 3, 9 / 13))

    def test_rare_block_and_even_latency_median(self):
        # The 19,833rd resample in each sorted tail includes four copies of the rare block out of eight.
        seed, regret, severe = 123, [0.0] * 7 + [1.0], [-0.5] * 8
        times = [(2, 3)] * 7 + [(11, 5)]
        rate = intervals.upper(seed, 32, regret, severe, times)
        self.assertEqual(rate, (0.5, -0.5, 13 / 8))
        times = [(1, 5)] * 7 + [(9, 5)]
        latency = intervals.upper(seed, 1, regret, severe, times)
        self.assertEqual(latency, (0.5, -0.5, 1.0))

    def test_latency_draws_a_separate_panel(self):
        def draws(seed, domain, n):
            self.assertEqual(seed, 100)
            self.assertIn((domain, n), {("quality", 2), ("latency", 3)})
            return repeat(tuple(range(n)), intervals.REPLICATES)

        with patch.object(intervals, "_samples", side_effect=draws):
            bounds = intervals.upper(100, 1, [1, 0], [0, -1], [(5, 1), (2, 7), (3, 2)])
        self.assertEqual(bounds, (0.5, -0.5, 1.5))

    def test_incomplete_or_invalid_pairs(self):
        for args in (
            (32, [], [], []),
            (32, [0], [], [(1, 1)]),
            (32, [0], [0], [(2, 1), (1, 1)]),
            (1, [0], [0], []),
            (1, [0], [0], [(1, 0)]),
            (32, [float("nan")], [0], [(1, 1)]),
            (2, [0], [0], [(1, 1)]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                intervals.upper(0, *args)


if __name__ == "__main__":
    unittest.main()
