"""Ordinary checks with small synthetic examples. No measurement archive is needed."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import review
from outcomes import (
    ARMS,
    decode,
    demand,
    empirical,
    exact,
    ordering,
    reproduce,
    solve,
    stamp,
    trade,
    variance_pair,
)
from study import PRIMARY, assess, risk, sign, upper, winner


class Checks(unittest.TestCase):
    def test_terminal_counterexamples(self):
        self.assertEqual(variance_pair([1, 0], [1, 2]), (0.5, 1.0, -0.25))
        self.assertEqual(variance_pair([1, 2], [1, 2]), (0.5, 0.0, 0.25))
        for s in [24, 25]:
            for a in [1, 2]:
                rewards = [trade("clinic", 3 * s + a, y)[0] for y in [1, 2]]
                self.assertEqual(
                    rewards, [(1.0 - a / 2) / 4, ((0.0 if a == 1 else 2.0) - a / 2) / 4]
                )

    def test_streams_and_rust_ticket_order(self):
        tapes = reproduce(4839, 2)
        tags = [
            15099355877569818794,
            6105106166876714090,
            6379515058634690026,
            292221248640214841,
            5429042361293980857,
        ]
        self.assertEqual([stamp(tapes[a]) for a in ARMS], tags)
        self.assertEqual(tapes["C"][2::3], tapes["I"][2::3])
        self.assertEqual(empirical(tapes["C"]), empirical(tapes["S"]))
        self.assertEqual(empirical(tapes["B"]), empirical(tapes["F"]))

    def test_action_specific_demand_counts(self):
        self.assertEqual(demand(1, 78), 3)
        self.assertEqual(demand(0, 64), 1)
        self.assertEqual(exact(False)[3], [7, 28, 43, 50])
        self.assertEqual(exact(True)[3], [1, 28, 43, 56])

    def test_terminal_and_stages(self):
        self.assertEqual(trade("shop", 0, 2), (0.0, 9))
        self.assertEqual(trade("clinic", 0, 2), (-0.5, 9))
        v, q = solve("shop", [[1, 0, 0, 0]] * 96)
        self.assertEqual(q[72:75], [0.0, -0.125, -0.25])
        self.assertLess(v, 0.0)
        self.assertEqual(solve("shop", [[1, 0, 0, 0]] * 96, q)[0], v)

    def test_planner_rejects_an_unbalanced_count(self):
        with self.assertRaisesRegex(ValueError, "inconsistent cell counts"):
            solve("shop", [[1, 0, 0, 0]] * 95 + [[1, 1, 0, 0]])

    def test_grid_ties_and_deduplication(self):
        self.assertEqual(
            [decode(i)[2] for i in range(3, 7)], [0.004, 0.008, 0.016, 0.032]
        )
        scores = {(3, "M"): 0.2, (3, "L"): 0.2 - 5e-11, (17, "M"): 0.2}
        self.assertEqual(winner(scores), (3, "L"))
        self.assertEqual(winner(scores, True), (3, "M"))
        self.assertEqual(decode(18), ("huber", 14, 0.032))
        self.assertEqual(len(ordering(2, dict.fromkeys(ARMS + "GX", (3, "M")))["C"]), 1)

    def test_discordance_and_mean(self):
        self.assertEqual(sign(0, 0), 1.0)
        self.assertGreater(sign(33, 15), PRIMARY)
        self.assertLess(sign(34, 14), PRIMARY)
        self.assertEqual(assess([0.001] * 48)[-1], 0)
        self.assertEqual(assess([0.002, 0.001] * 24)[-1], 1)
        self.assertEqual(assess([0.005] * 47 + [-1.0])[-1], 0)
        self.assertEqual(assess([1e-10, -1e-10])[-1], 0)

    def test_severe_union_uses_histories(self):
        self.assertEqual(risk([-0.025, -0.03, 0.2], [0.0, -0.04, -0.01])[:2], (2, 1))
        self.assertAlmostEqual(upper(0, 48), 1 - 0.0125 ** (1 / 48))

    def test_missing_archive_and_invalid_mode(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(review, "locked", return_value="synthetic"),
        ):
            with self.assertRaisesRegex(ValueError, "archive inventory"):
                review.review(Path(folder))
            with self.assertRaisesRegex(ValueError, "writing requires collection"):
                review.review(Path(folder), write=True)


if __name__ == "__main__":
    unittest.main()
