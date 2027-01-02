"""Check replay pairing, numerical witnesses, and the exact policy comparison."""

import json
import lzma
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.quality import review


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = lzma.decompress(review.ARCHIVE.read_bytes())
        cls.groups = review.restore(cls.raw)

    def test_all_cases(self):
        groups = self.groups
        self.assertEqual(list(groups), review.short.qa.CASES)
        for rows in groups.values():
            self.assertEqual([r["spec"]["seed"] for r in rows], list(range(8501, 8507)))
        doc = (review.HERE / "README.md").read_text()
        self.assertIn(review.sha(self.raw), doc)
        for table in "\n".join(review.tables(groups)).split("\n\n"):
            self.assertIn(table, doc)

    def test_counterexamples(self):
        trial = review.witness(self.groups, "cliff", "dqn", 8506)
        self.assertEqual(trial["paths"]["rust"], [36, 24, 12, 24])
        self.assertEqual(trial["paths"]["jax"], [36, *range(24, 36), 47])
        scores = trial["quality"]
        self.assertLess(scores["rust"]["q_rmse"], scores["jax"]["q_rmse"])
        self.assertLess(scores["rust"]["start"], scores["jax"]["start"])
        adverse = review.witness(self.groups, "cliff", "dqn", 8504)
        state = min(adverse["jax"]["changes"], key=lambda x: x["contribution"])
        self.assertEqual((state["state"], state["old"], state["new"]), (29, 1, 3))
        self.assertAlmostEqual(state["contribution"], -6.6815931)
        trial = review.witness(self.groups, "lake", "double", 8502)
        self.assertNotIn("first_loss_failure", trial["jax"])
        self.assertEqual(trial["controls"]["first_loss_failure"]["step"], 525)
        self.assertEqual(trial["controls"]["changes"], [])

    def test_controls_change_goal_decisions(self):
        trials = review.flat(self.groups["cliff", k] for k in ("dqn", "double"))
        self.assertEqual(len(trials), 12)
        self.assertEqual(
            sum(r["goals"]["jax"] != r["goals"]["controls"] for r in trials), 5
        )
        self.assertTrue(
            all(r["actions"]["jax"] != r["actions"]["controls"] for r in trials)
        )

    def test_changes_to_prefix_and_last_shared_loss(self):
        row = json.loads(self.raw.splitlines()[1])
        spec = row["spec"]
        key = spec["task"], spec["method"], spec["seed"]
        old = review.baseline()[key]
        changed = row["fixture"] | {"initial": "0" * 64}
        for update in ({"fixture": changed}, {"prefix": "0" * 64}):
            with self.assertRaisesRegex(ValueError, "in the prefix"):
                review.check_prefix(row | update, old, key)
        row["rust"]["losses"][64] += 1
        review.check_prefix(row, old, key)
        row["rust"]["losses"][63] += 1
        with self.assertRaisesRegex(ValueError, "Rust loss 64"):
            review.check_prefix(row, old, key)

    def test_network_summary_and_raw_q(self):
        row = json.loads(self.raw.splitlines()[1])
        row["jax"]["values"][0][0] += 100
        with self.assertRaisesRegex(ValueError, "values summary"):
            review.check_numerics(row)
        gap = review.gap([1, 2, 3], [1, 0, 0])
        review.check_network(gap, 3, False)
        for first in (2, None, -1):
            with self.assertRaises(ValueError):
                review.check_network(gap | {"first": first}, 3, False)
        with self.assertRaises(ValueError):
            review.check_network(gap, 3, True)

    def test_first_loss_and_asymmetric_tolerance(self):
        a = [1, 1 + 2**-23, 1.000055001]
        b = [1, 1, 1]
        row = {
            "rust": {"losses": a},
            "jax": {"losses": b, "gap": {"losses": review.gap(a, b)}},
        }
        self.assertEqual(review.loss_steps(row, "jax"), (2, 3))
        self.assertEqual(review.gap(b, a)["outside"], 0)
        self.assertEqual(review.first_step([-0.0], [0.0]), 1)

    def test_cliff_success_loop_and_reset(self):
        reached, score = review.cliff({36: 0, **dict.fromkeys(range(24, 35), 1), 35: 2})
        self.assertTrue(reached)
        self.assertAlmostEqual(score, -sum(0.95**t for t in range(13)))
        for action, cost in ((1, 100), (3, 1)):
            reached, score = review.cliff({36: action})
            self.assertFalse(reached)
            self.assertAlmostEqual(score, -cost * (1 - 0.95**256) / 0.05)
        self.assertEqual(review.cliff_rollout({35: 2}, 35), (True, -1.0, [35, 47]))
        reached, score, path = review.cliff_rollout({25: 2, 36: 3}, 25)
        self.assertFalse(reached)
        self.assertEqual(path, [25, 36, 36])
        self.assertAlmostEqual(score, -99 - (1 - 0.95**256) / 0.05)

    def test_seed_pairing_and_direction(self):
        rows = []
        for seed, delta in enumerate([-4, -2, -1, 0, 0, 6]):
            scores = {
                k: dict.fromkeys(review.METRICS, seed + d)
                for k, d in (("rust", delta), ("jax", 0))
            }
            rows.append(
                {
                    "spec": {"task": "cliff", "method": "dqn", "seed": seed},
                    "quality": scores,
                }
            )
        stats = review.paired(rows, "jax")["mean"]
        self.assertEqual(stats["median_interval"], (-4, 6))
        self.assertEqual(stats["median_delta"], -0.5)
        self.assertEqual((stats["worse"], stats["better"]), (3, 1))

    def test_legal_tie_order_and_change_direction(self):
        fixture = {"live": [1], "legal": [[3, 0]]}
        before = review.greedy(fixture, [[1, 1]])
        after = review.greedy(fixture, [[1, 2]])
        effect = {"state": 1, "old": 3, "new": 0, "contribution": -1, "visits": 0.5}
        change = {"states": [effect], "mean_delta": -1, "residual": 0}
        review.check_change(change, before, after, -1)
        with self.assertRaisesRegex(ValueError, "greedy"):
            review.check_change(change, after, before, -1)
        with self.assertRaisesRegex(ValueError, "contributions"):
            review.check_change(change | {"residual": 0.1}, before, after, -1)


if __name__ == "__main__":
    unittest.main()
