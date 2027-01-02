"""Regression checks for the two paired return-horizon panels."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ppo import report

REVIEW = bool(os.environ.get("ARBOLEARN_REVIEW_TREE"))
if __name__ == "__main__" and "--archive" in sys.argv:
    REVIEW = True
    sys.argv.remove("--archive")


@unittest.skipUnless(REVIEW, "published PPO panels require --archive")
class HorizonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = report.DATA / "cases.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Restore {path} for --archive")
        cls.rows = list(report.records(path))

    def read(self, rows):
        with patch.object(report, "records", return_value=rows):
            return report.read([None])

    def test_pilot_retains_every_dispatch_failure(self):
        runs = self.read(self.rows)
        for seed in report.PILOT:
            pair = runs["dispatch", seed, "state"]
            for baseline in ("gae", "gae_matched"):
                self.assertGreater(pair["plan"]["gap"], pair[baseline]["gap"])

    def test_conditioning_did_not_help_every_dispatch_policy(self):
        runs = self.read(self.rows)
        losses = []
        for seed in report.FOLLOW:
            state, action = (
                runs["dispatch", seed, fit]["plan"] for fit in ("state", "action")
            )
            self.assertEqual(state["env"], action["env"])
            if action["gap"] > state["gap"]:
                losses.append(seed)
        self.assertEqual(losses, [12313, 12318, 12330])

    def test_duplicate_row_or_missing_tail_cannot_change_the_contrast(self):
        for changed in (
            self.rows + self.rows[:1],
            [r for r in self.rows if r["phase"] != "gae_pre_tail"],
        ):
            with self.assertRaises(ValueError):
                self.read(changed)

    def test_dispatch_gap_uses_the_actual_holdout_seed(self):
        row = next(r for r in self.rows if r["task"] == "dispatch")
        with self.assertRaises(ValueError):
            report.validate(row | {"gap": row["gap"] + 0.01})

    def test_partial_update_and_its_optimizer_steps_must_balance(self):
        row = next(r for r in self.rows if r["tail_samples"] > 0)
        for k in ("tail_samples", "tail_adam", "env", "adam"):
            with self.assertRaises(ValueError):
                report.validate(row | {k: 0})

    def test_equal_sample_controls_are_an_independent_repeat(self):
        rows = self.rows.copy()
        for i, row in enumerate(rows):
            if (row["task"], row["fit"], row["phase"]) == ("reach", "action", "gae"):
                rows[i] = row | {"mean_return": row["mean_return"] + 0.01}
                break
        with self.assertRaises(ValueError):
            self.read(rows)


class HorizonProtocol(unittest.TestCase):
    def test_partial_dispatch_update(self):
        seed = 1
        holdout = seed ^ 0xE7A1000000000000
        row = dict.fromkeys(report.FIELDS, 0)
        row.update(
            task="dispatch",
            seed=seed,
            fit="state",
            phase="gae_matched",
            env=1,
            samples=1,
            updates=1,
            adam=4,
            tail_samples=1,
            tail_adam=4,
            collection_s=1,
            training_s=1,
            seconds=2,
            eval_seed=holdout,
            eval_episodes=512,
            eval_steps=2048,
            mean_return=-report.optimum(holdout),
        )
        report.validate(row)
        for key in ("gap", "tail_samples", "tail_adam", "env", "adam"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                report.validate(row | {key: row[key] + 1})

    def test_pilot_bootstrap_counts_ordered_draws_and_preserves_pairs(self):
        self.assertEqual(sum(n for _, n in report.resamples(8)), 8**8)
        self.assertEqual(report.interval([-2] * 8), (-2, -2))


if __name__ == "__main__":
    unittest.main()
