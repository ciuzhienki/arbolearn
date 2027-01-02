"""Exercise choice and cost checks separately from policy evaluation."""

import csv
import unittest
from types import SimpleNamespace

from review import HERE, TRIALS, Tails, records, replay, trial

MENU = (0, "-" * 37)
SCORES = ["-64", "0", "0"] * 2


def rows(*commands, probes=48):
    yield ["tail", "adaptive", "0", "96", *([str(probes)] * 37), "2" * 37, *SCORES]
    for tag, policy in zip(("whole", "guard"), commands):
        yield ["tail", tag, policy, *SCORES]


class LocalTests(unittest.TestCase):
    def test_four_falls_switch_one_state(self):
        selected = "3" * 11 + "2" + "3" * 25
        falls = [3] * 37
        falls[11] = 4
        candidates = rows("3" * 37, selected)
        guard, base, adaptive = trial(candidates, MENU, 0.99, 0, 96, 18, falls, False)
        self.assertEqual(guard.commands, selected)
        self.assertEqual((guard.probes, base.probes, adaptive.probes), (48, 0, 1776))
        with self.assertRaisesRegex(ValueError, "local rule"):
            trial(rows("3" * 37, "2" * 37), MENU, 0.99, 0, 96, 18, falls, False)

    def test_matching_actions_still_charge_their_own_probes(self):
        falls = [4] + [0] * 36
        local = trial(rows("2" * 37), MENU, 0.99, 0, 96, 18, falls, False)
        self.assertEqual([r.probes for r in local], [48, 0, 1776])
        global_rule = trial(rows(), MENU, 0.99, 0, 96, 19, falls, False)
        self.assertEqual([r.probes for r in global_rule], [1776] * 3)

    def test_impossible_cost_or_calibration(self):
        with self.assertRaisesRegex(ValueError, "probe cost"):
            trial(rows(probes=49), MENU, 0.99, 0, 96, 19, [0] * 37, False)
        data = iter([["tail", "pilot", "800", "0", "0", "4" * 37]])
        with self.assertRaisesRegex(ValueError, "inconsistent falls"):
            next(records(data, 800))

    def test_minimum_paired_difference_can_be_positive(self):
        stats = Tails()
        left = SimpleNamespace(
            commands="2" * 37, scores=(-10.0, 0.0, 0.0, -12.0, 0.0, 0.0)
        )
        right = SimpleNamespace(
            commands="3" * 37, scores=(-11.0, 0.0, 0.0, -14.0, 0.0, 0.0)
        )
        sums = {
            name: [*(x * TRIALS for x in row.scores), 0, 0, 0]
            for name, row in (("guard", left), ("ref", right))
        }
        stats.add(800, sums["guard"], sums["ref"], [left] * TRIALS, [right] * TRIALS)
        self.assertEqual(stats.worst, [-10, -11, 1, -12, -14, 2])

    def test_reject_a_spurious_fallback(self):
        with (HERE / "replay.csv").open() as file:
            row = next(csv.reader(file))
        row[-3] = "1"
        with self.assertRaisesRegex(ValueError, "fallback"):
            replay(iter([row]))


if __name__ == "__main__":
    unittest.main()
