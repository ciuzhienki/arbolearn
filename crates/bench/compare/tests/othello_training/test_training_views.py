"""Test the independent reference assignment and board transforms."""

import sys
import unittest
from pathlib import Path

import numpy as np

COMPARE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(COMPARE / "training"))

from training_objective import labels, single_values, value_rows
from training_record import policy_target, training_views
from training_views import orientations


class TrainingViewsTest(unittest.TestCase):
    def test_ordinary_and_transformed_appearances_alternate_per_sample(self):
        ids = np.array([[7, 7, 8], [8, 7, 7]])
        views = orientations("d4-alternate", ids)
        np.testing.assert_array_equal(views, [0, 1, 0, 3, 0, 4])
        ids = np.full((7, 2), 17)
        pairs = orientations("d4-alternate", ids).reshape(-1, 2)
        np.testing.assert_array_equal(pairs[:, 0], np.zeros(7))
        np.testing.assert_array_equal(np.sort(pairs[:, 1]), np.arange(1, 8))

    def test_ranking_never_changes_payoffs_or_admits_illegal_actions(self):
        scores = np.array([[0, 0, -1, 99], [1, 0, -1, 99]])
        legal = scores < 2
        args = {
            "target_temperature": 1 / np.log(2),
            "target_optimality": 1,
            "root_value_weight": 0.25,
        }
        policy, y = labels(scores, legal, **args, root_value_target="policy")
        np.testing.assert_allclose(
            policy, [[4 / 9, 4 / 9, 1 / 9, 0], [4 / 6, 1 / 6, 1 / 6, 0]]
        )
        np.testing.assert_allclose(y, [-1 / 9, 0.5])
        for opts, expected in [
            ({}, [0, 1]),
            ({"root_value_epsilon": 0.6}, [-0.2, 0.4]),
            ({"root_value_target": "uniform"}, [-1 / 3, 0]),
            ({"root_value_temperature": 1 / np.log(2)}, [-0.2, 3 / 7]),
        ]:
            actual, result = labels(scores, legal, **args, **opts)
            np.testing.assert_array_equal(policy, actual)
            np.testing.assert_allclose(result, expected)
        data = {"source": "children"}
        rows = np.array([[1, 0], [0, 1]])
        np.testing.assert_array_equal(value_rows(data, rows, y), y)
        data["augmentation"] = "d4-cycle"
        np.testing.assert_array_equal(value_rows(data, rows, y), y[[1, 0, 0, 1]])
        with self.assertRaisesRegex(ValueError, "separate"):
            value_rows({"source": "roots"}, rows, y)

    def test_single_critic_reuses_the_root_input_and_value_indices(self):
        scores = np.array([[1, -1, 50], [1, 0, -1]], np.float32)
        legal = scores <= 1
        original = np.ones(2, np.float32)
        policy, target = labels(scores, legal, root_value_epsilon=0.25)
        np.testing.assert_array_equal(policy, [[1, 0, 0], [1, 0, 0]])
        data = {"source": "roots"}
        np.testing.assert_allclose(single_values(data, original, target, None), 0.75)
        self.assertIs(single_values(data, original, None, None), original)
        for source in ("separate", "children", "tree"):
            data = {"source": source}
            with self.assertRaisesRegex(ValueError, "--root-value-weight"):
                single_values(data, original, target, None)
            self.assertIs(single_values(data, original, target, 0.25), original)

    def test_root_targets_ignore_padding_and_split_ties(self):
        scores = np.array([[1, 0, 1, np.nan], [0, 0, -1, np.inf]], np.float32)
        legal = np.array([[True, True, True, False]] * 2)
        hard = [[0.5, 0, 0.5, 0], [0.5, 0.5, 0, 0]]
        np.testing.assert_array_equal(policy_target(scores, legal), hard)
        np.testing.assert_allclose(
            policy_target(scores, legal, epsilon=0.3),
            [[0.45, 0.1, 0.45, 0], [0.45, 0.45, 0.1, 0]],
        )
        np.testing.assert_allclose(
            policy_target(scores, legal, temperature=1 / np.log(2)),
            [[0.4, 0.2, 0.4, 0], [0.4, 0.4, 0.2, 0]],
        )
        np.testing.assert_array_equal(
            policy_target(scores, legal, temperature=5e-324), hard
        )
        with self.assertRaises(ValueError):
            policy_target(scores, legal, epsilon=0, temperature=1)
        with self.assertRaises(ValueError):
            policy_target(scores, legal, epsilon=np.nan)
        with self.assertRaises(ValueError):
            policy_target(scores, legal & False)

    def test_same_schedule_as_rust(self):
        ids = np.array(
            [
                [4, 1, 0, 2, 3, 4, 1, 2],
                [1, 0, 2, 1, 4, 1, 0, 3],
                [3, 2, 0, 3, 4, 2, 3, 0],
                [0, 0, 0, 0, 2, 4, 2, 1],
            ]
        )
        expected = [
            [4, 1, 3, 2, 0, 5, 6, 7],
            [3, 2, 5, 4, 6, 7, 0, 1],
            [3, 0, 5, 2, 7, 6, 4, 1],
            [6, 7, 4, 5, 3, 0, 1, 2],
        ]
        out = orientations("d4-balanced", ids)
        np.testing.assert_array_equal(out.reshape(ids.shape), expected)
        with self.assertRaisesRegex(ValueError, "eight"):
            orientations("d4-balanced", ids[:, :7])

    def test_independent_heads_keep_masks_actions_and_values_aligned(self):
        rng = np.random.default_rng(4)
        ids = rng.integers(0, 53, (103, 32))
        children = rng.integers(0, 53, (103, 32))
        obs = np.zeros((53, 64, 2))
        obs[:, 10, 0] = 1
        legal = np.zeros((53, 65), dtype=bool)
        legal[:, [10, 64]] = True
        result = rng.normal(size=53)
        inputs = obs, legal, legal.astype(float) / 2, obs, result
        views, batches = training_views(
            {"augmentation": "d4-balanced"}, inputs, (ids, children)
        )
        np.testing.assert_array_equal(batches[0], batches[1])
        np.testing.assert_array_equal(
            views[1][:, :64], views[0][..., 0].reshape(-1, 64)
        )
        np.testing.assert_array_equal(views[1][:, 64], True)
        np.testing.assert_array_equal(views[2], views[1].astype(float) / 2)
        np.testing.assert_array_equal(views[4], result[children.ravel()])
        for data, indices in [(views[0], ids), (views[3], children)]:
            move = np.argmax(data[..., 0].reshape(-1, 64), axis=1)
            for batch in move.reshape(-1, 32):
                _, counts = np.unique(batch, return_counts=True)
                np.testing.assert_array_equal(counts, [4] * 8)
            for x in np.unique(indices):
                visits = move[indices.ravel() == x]
                for i in range(0, visits.size, 8):
                    group = visits[i : i + 8]
                    self.assertEqual(np.unique(group).size, group.size)
