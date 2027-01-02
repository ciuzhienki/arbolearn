"""Check pairing, the refresh boundary, and the direction of target changes."""

import lzma
import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from training.quality.targets import review


def trial(seed=8501):
    return {
        "spec": {"task": "lake", "method": "dqn", "sync": 7, "seed": seed},
        "fixture": {"live": [1], "legal": [[0, 1]], "replay": "shared"},
        "prefix": "same",
        "initial": [[0.0, 0.0]],
        "optimal": [[1.0, 2.0]],
        "quality": {
            name: dict.fromkeys(review.replay.METRICS, 0.0)
            for name in ("initial", "optimal", *review.MODELS)
        },
        **{
            name: {
                "losses": [0.0] * 8,
                "weights": {"online": "same", "target": "same"},
                "gap": {k: {"outside": 0} for k in review.replay.FIELDS},
            }
            for name in review.MODELS
        },
    }


class Targets(unittest.TestCase):
    def test_refresh_changes_only_future_losses(self):
        original = trial()
        for name in review.MODELS:
            frozen = deepcopy(original)
            frozen[name]["losses"][7] = 2.0
            review.paired_input(frozen, original, True)
            frozen[name]["losses"][6] = -0.0
            first, gap = review.prefix(frozen, original, name)
            self.assertEqual((first, gap["outside"]), (7, 0))
            review.paired_input(frozen, original, True)
            frozen[name]["losses"][6] = 0.5
            with self.assertRaisesRegex(ValueError, "before first refresh"):
                review.paired_input(frozen, original, True)
            frozen[name]["losses"][6] = 0.0
            frozen[name]["weights"]["target"] = "old"
            with self.assertRaisesRegex(ValueError, "final update"):
                review.paired_input(frozen, original, True)

    def test_fixed_labels_change_the_first_loss_but_keep_the_replay(self):
        original = trial()
        oracle = deepcopy(original)
        oracle["rust"]["losses"][0] = 1.0
        review.paired_input(oracle, original, False)
        for change in (
            lambda r: r["fixture"]["legal"][0].reverse(),
            lambda r: r["fixture"].update(replay="changed"),
            lambda r: r.update(prefix="changed"),
            lambda r: r.update(initial=[[0.0, 2.0]]),
            lambda r: r["optimal"][0].reverse(),
        ):
            row = deepcopy(oracle)
            change(row)
            with self.assertRaisesRegex(ValueError, "different replay"):
                review.paired_input(row, original, False)

    def test_repaired_and_new_failures_are_not_netted(self):
        before = [trial(seed) for seed in range(8501, 8507)]
        after = deepcopy(before)
        for i in (0, 1, 2):
            before[i]["jax"]["gap"]["values"]["outside"] = 2
        for i in (2, 3):
            after[i]["jax"]["gap"]["losses"]["outside"] = 1
        self.assertEqual(review.switches(before, after, "jax", review.failed), "2 / 1")
        after[0]["quality"]["rust"]["start"] = 2.0
        after[1]["quality"]["rust"]["mean"] = -3.0
        self.assertEqual(
            list(review.policy_delta(before, after))[-2:], ["0 / 1", "1 / 0"]
        )
        with self.assertRaisesRegex(ValueError, "paired seed"):
            list(review.policy_delta(before, reversed(after)))

    def test_ties_need_two_different_maximizing_actions(self):
        row = trial()
        row["fixture"]["legal"] = [[2, 0, 1]]
        row["actions"] = {"rust": {1: 2}, "jax": {1: 0}, "controls": {1: 2}}
        row["optimal"] = [[1.0, 1.0, 2.0]]
        self.assertEqual(review.tied_best(row, "jax"), 0)
        row["optimal"] = [[2.0, 2.0, 1.0]]
        self.assertEqual(review.tied_best(row, "jax"), 1)
        self.assertEqual(review.tied_best(row, "controls"), 0)

    def test_archived_counterexamples(self):
        groups = review.restore(
            lzma.decompress(review.ARCHIVE.read_bytes()),
            lzma.decompress(review.replay.ARCHIVE.read_bytes()),
        )
        self.assertEqual([len(rows) for rows in groups.values()], [6] * 9)
        cliff = groups["cliff", "Oracle"]
        self.assertEqual(
            [sum(review.tied_best(r, m) for r in cliff) for m in review.PEERS],
            [55, 45],
        )
        self.assertTrue(all(r["goals"][m] for m in review.MODELS for r in cliff))
        inventory = groups["inventory", "Oracle"]
        self.assertEqual(
            sum(any(g["rust"] for _, g in review.margins(r)) for r in inventory), 5
        )


if __name__ == "__main__":
    unittest.main()
