"""Offline checks for the skipped-copy experiment and its held-out comparison."""

import json
import lzma
import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from training.quality.refresh import review
from training.quality.refresh.confirm import review as confirm
from training.quality.refresh.periods import review as periods


class TargetCopies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with lzma.open(review.ARCHIVE, "rt") as stream:
            cls.first = json.loads(next(stream))
        cls.case = next(review.cases())

    def test_rejects_a_shifted_fork_even_when_count_and_values_match(self):
        row = deepcopy(self.first)
        row["omitted"][0]["step"] -= 7
        with self.assertRaisesRegex(ValueError, "observation time"):
            list(review.read_run(row, self.case))

    def test_detects_permuted_action_values_and_wrong_quality(self):
        row = deepcopy(self.first)
        row["legal"][36].reverse()
        with self.assertRaisesRegex(ValueError, "bad q_rmse"):
            list(review.read_run(row, self.case))
        row = deepcopy(self.first)
        row["observed"][0]["quality"]["mean"] += 1
        with self.assertRaisesRegex(ValueError, "bad mean"):
            list(review.read_run(row, self.case))

    def test_independent_cycle_and_discount_checks_agree_on_every_first_panel_policy(
        self,
    ):
        count = 0
        with lzma.open(review.ARCHIVE, "rt") as stream:
            for line, case in zip(stream, review.cases(), strict=True):
                for branch in review.read_run(json.loads(line), case):
                    for row in branch:
                        self.assertEqual(
                            confirm.play("".join(map(str, row.actions))), row.goals
                        )
                        count += 1
        self.assertEqual(count, 10584)

    def test_an_improving_error_can_hide_a_strict_loop(self):
        with lzma.open(review.ARCHIVE, "rt") as stream:
            case, run = next(
                (case, json.loads(line))
                for line, case in zip(stream, review.cases(), strict=True)
                if case[0]["seed"] == 1877008 and case[0]["method"] == "double"
            )
        main, _ = review.read_run(run, case)
        before, after = [r for r in main if r.step in (959, 966)]
        self.assertTrue(before.goals[36])
        self.assertLess(after.rmse, before.rmse)
        self.assertEqual(after.path, [36, 24, 12, 12])
        self.assertEqual(review.divergence(before, after), 24)
        self.assertGreater(after.gaps[24], 0)

    def test_sign_conditions_on_non_ties_and_uses_requested_tail(self):
        self.assertEqual(confirm.sign(0, 0), 1)
        self.assertEqual(confirm.sign(3, 1), 5 / 16)
        self.assertEqual(confirm.sign(1, 3), 15 / 16)
        with self.assertRaisesRegex(ValueError, "action map"):
            confirm.play("0" * 36)


class SustainedCopies(unittest.TestCase):
    def test_first_skipped_copy_matches_the_longer_schedule(self):
        with lzma.open(periods.ARCHIVE, "rt") as f:
            short, long = (json.loads(next(f)) for _ in range(2))
        periods.paired(short, long)
        changed = deepcopy(long)
        changed["losses"][6] += 0.5
        with self.assertRaisesRegex(ValueError, "before the first copy"):
            periods.paired(short, changed)
        long["observed"][1]["values"][0][0] += 1
        with self.assertRaisesRegex(ValueError, "step 14"):
            periods.paired(short, long)

    def test_lower_q_error_can_change_an_optimal_policy_into_a_loop(self):
        with lzma.open(periods.ARCHIVE, "rt") as f:
            a, b = [
                periods.check(json.loads(line), case)[-1]
                for line, case in zip(f, periods.cases(), strict=True)
                if case[0]["seed"] == 2877002
                and case[0]["task"] == "cliff"
                and case[0]["method"] == "double"
            ]
        self.assertLess(a["q_rmse"], b["q_rmse"])
        self.assertLess(a["mean"], b["mean"])
        self.assertEqual((a["suboptimal"], b["suboptimal"]), (5, 0))
        self.assertEqual((a["reset_goal"], b["reset_goal"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
