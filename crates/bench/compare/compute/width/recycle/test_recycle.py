"""Test invisible futures, budget conservation, and every possible payoff bound."""

import itertools
import unittest

import review
from policy import Frame, allocate, fixed, interpolate


def point(visits, *, action=0, lo=-1, hi=1, q=0, done=False):
    return Frame(
        action, 0, lo, hi, q, 0.0, visits, visits, visits * 3, visits * 17, done
    )


class TestRecycle(unittest.TestCase):
    def test_complete_bound_algebra(self):
        for x, y in itertools.product((-1, 0, 1), repeat=2):
            for upper in range(x, 2):
                for lower in range(-1, y + 1):
                    state = point(34, action=1, lo=lower, hi=upper)
                    self.assertEqual(state.pick(False), 1)
                    self.assertEqual(state.switch, lower >= upper)
                    if state.switch:
                        self.assertGreaterEqual(y, x)
                        self.assertIn(
                            state.reason(), ("new_win", "old_loss", "draw", "both")
                        )
                    else:
                        self.assertEqual(state.pick(True), 0)
                        self.assertIsNone(state.reason())

    def test_active_and_solved_counts(self):
        for sizes in itertools.product((0, 1, 4, 16), repeat=3):
            tracks = []
            for k in sizes:
                if k:
                    tracks.append(
                        [point(32 + i, done=i == k and k != 16) for i in range(k + 1)]
                    )
                else:
                    tracks.append([point(12, done=True)])
            for level in ("all", "limited"):
                spare = min(20 * sizes.count(0), 32 if level == "limited" else 96)
                total = sum(t[0].visits for t in tracks) + min(spare, sum(sizes))
                for mode in (
                    "one",
                    "eighth",
                    "half",
                    "weak",
                    "progress",
                    "conflict",
                    "defer",
                ):
                    ends = allocate(tracks, 32, level, mode)
                    self.assertEqual(sum(p.visits for p in ends), total)
                    self.assertLessEqual(total, 96)

    def test_policy_does_not_inspect_unpaid_outcomes(self):
        class Track:
            def __init__(self, states):
                self.states = states
                self.next = 0

            def __getitem__(self, k):
                if k != self.next:
                    raise ValueError("future peek")
                self.next += 1
                return self.states[k]

        for mode in ("weak", "defer", "progress", "conflict"):
            traces = [
                Track([point(30, done=True)]),
                Track([point(32, q=-1), point(33, action=1, lo=1), point(34)]),
                Track([point(32), point(33), point(34)]),
            ]
            ends = allocate(traces, 32, "all", mode)
            self.assertEqual([p.visits for p in ends], [30, 33, 33])

    def test_remaining_allowance_can_bind_before_horizon(self):
        tracks = [[point(31, done=True)]] + [
            [point(32, q=q), point(33)] for q in (10, -10)
        ]
        self.assertEqual(
            [p.visits for p in allocate(tracks, 32, "limited", "weak")], [31, 32, 33]
        )
        self.assertEqual(
            [p.visits for p in allocate(tracks, 32, "all", "half")], [31, 33, 32]
        )

    def test_bound_checks_include_unchosen_edges(self):
        row = "D 0 B 32 31 45 1 20 0 41"
        truth = {1: 1, 2: -1}
        self.assertEqual(review.read_track(iter([row]), 0, "5", truth)[0].visits, 32)
        for bad in ["28", "21x", "22x", "33", "0"]:
            with self.assertRaises(ValueError):
                review.read_track(iter([row.replace("20", bad)]), 0, "5", truth)

    def test_fixed_cap_uses_integer_interpolation(self):
        self.assertEqual(interpolate([100, 130, 130], 130), (1, 0, 1))
        mix = interpolate([100, 120, 150], 135)
        result = fixed(
            [[point(32), point(33), point(34)]] * 2, [(1 << 63) - 1, 1 << 63], mix
        )
        self.assertEqual([p.visits for p in result], [34, 33])
        with self.assertRaises(ValueError):
            interpolate([1, 10], 11)

    def test_zero_event_risk_threshold(self):
        self.assertGreaterEqual(review.upper(0, 139, review.ALPHA), 0.05)
        self.assertLess(review.upper(0, 140, review.ALPHA), 0.05)


if __name__ == "__main__":
    unittest.main()
