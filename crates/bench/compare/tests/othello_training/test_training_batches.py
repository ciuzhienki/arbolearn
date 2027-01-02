"""Check the independent order and view reconstruction for Othello batches."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import replay_metrics
import training_record


class TrainingBatchesTest(unittest.TestCase):
    def test_rows_must_fit_the_device_index_type_before_conversion(self):
        rows = np.full((1, training_record.BATCH), 2**31, dtype=np.uint64)
        with self.assertRaisesRegex(ValueError, "int32"):
            training_record.batch_indices(rows, 2**32, "policy")
        rows -= 1
        checked = training_record.batch_indices(rows, 2**32, "policy")
        self.assertEqual(checked.dtype, np.int32)
        np.testing.assert_array_equal(checked, rows)

    def test_d4_transforms_slots_and_both_inputs_together(self):
        obs = np.zeros((2, 8, 8, 2), dtype=bool)
        obs[:, 1, 2, 0] = True
        legal = np.zeros((2, 65), dtype=bool)
        legal[:, [10, 64]] = True
        target = legal.astype(np.float32) / 2
        values = np.array([1, -1])
        inputs = obs, legal, target, obs[..., ::-1], values
        rows = np.arange(16).reshape(2, 8) % 2
        views, (p, v) = training_record.training_views(
            {"augmentation": "d4"}, inputs, (rows, 1 - rows)
        )
        np.testing.assert_array_equal(p, np.arange(16).reshape(rows.shape))
        np.testing.assert_array_equal(p, v)
        slots = [10, 17, 13, 22, 50, 41, 53, 46]
        for j, square in enumerate(slots + slots[1:] + slots[:1]):
            self.assertEqual(np.flatnonzero(views[0][j, ..., 0]).tolist(), [square])
            self.assertEqual(np.flatnonzero(views[1][j]).tolist(), [square, 64])
            self.assertEqual(views[2][j, square], 0.5)
            self.assertEqual(views[2][j, 64], 0.5)
            self.assertEqual(np.flatnonzero(views[3][j, ..., 1]).tolist(), [square])
        np.testing.assert_array_equal(views[4], values[(1 - rows).ravel()])

    def test_cycle_covers_all_views_independently_for_each_head(self):
        board = np.zeros((2, 8, 8, 2), dtype=bool)
        board[:, 1, 2, 0] = True
        legal = np.zeros((2, 65), dtype=bool)
        legal[:, [10, 64]] = True
        inputs = board, legal, legal.astype(float) / 2, board, np.array([-1, 1])
        policy = np.array([[0, 1], [1, 0]] * 5)
        values = np.array([[1, 0]] * 10)
        views, _ = training_record.training_views(
            {"augmentation": "d4-cycle"}, inputs, (policy, values)
        )
        with self.assertRaisesRegex(ValueError, "matching"):
            training_record.training_views(
                {"augmentation": "d4-cycle"}, inputs, (policy, values.T)
            )
        slots = [10, 17, 13, 22, 50, 41, 53, 46]
        for x, ids in ((views[0], policy), (views[3], values)):
            moves = np.argmax(x[..., 0].reshape(-1, 64), axis=1)
            for sample in range(2):
                choices = moves[ids.ravel() == sample]
                first_slot = np.flatnonzero(ids[0] == sample)[0]
                expected = [slots[(first_slot + 3 * i) % 8] for i in range(8)]
                np.testing.assert_array_equal(choices[:8], expected)
                np.testing.assert_array_equal(choices[:2], choices[8:])
            np.testing.assert_array_equal(moves[:2], [10, 17])
        np.testing.assert_array_equal(
            views[1][:, :64], views[0][..., 0].reshape(-1, 64)
        )
        self.assertTrue(views[1][:, 64].all())
        np.testing.assert_array_equal(views[2], views[1].astype(float) / 2)
        np.testing.assert_array_equal(views[4], inputs[-1][values.ravel()])

    def test_rounds_require_one_child_per_active_parent(self):
        # Two full rounds, then one child of the widest parent.
        good = np.array([0, 3, 4, 1, 2, 3, 1, 0])
        training_record.check_rounds(good, [3, 2])
        for order in ([0, 1, 3], [0, 3, 1, 2], [2, 3, 4, 1, 0, 0, 1]):
            with self.assertRaisesRegex(ValueError, "child rounds"):
                training_record.check_rounds(np.array(order), [3, 2])

    def test_siblings_use_the_middle_score_for_an_unpaired_child(self):
        roots = [
            {"values": [[2, 0], [4, 1], [6, -1]]},
            {"values": [[7, 1], [9, 1]]},
            {"values": [[11, -1], [13, 0], [14, 1]]},
        ]
        good = [2, 1, 0, 6, 3, 4, 5, 7]
        training_record.check_siblings(np.array(good + good[:5]), roots)
        training_record.check_siblings(np.array([1, 2, 0, 2, 1]), roots[:1])
        training_record.check_siblings(np.array([0]), roots)
        training_record.check_siblings(np.array([1]), roots[:1])
        # The first root alone has just one middle child. It must be
        # last, even if the record stops after the first draw of the pass.
        with self.assertRaisesRegex(ValueError, "sibling pairing"):
            training_record.check_siblings(np.array([0]), roots[:1])
        for bad in [[0, 2], [3, 6], [5, 0], good + [7, 2]]:
            with self.assertRaisesRegex(ValueError, "sibling pairing"):
                training_record.check_siblings(np.array(bad), roots)

    def test_strata_check_each_packet_and_reset_at_a_pass_boundary(self):
        labels = [-1, -1, 0, 1, 1]
        # A size-three packet takes one of each, then one loss and one win
        # to finish the pass. The next pass starts with a loss on a tie.
        training_record.check_strata(np.array([[0, 2, 3], [4, 1, 0]]), labels)
        for rows in [[[0, 1, 2]], [[0, 2, 3], [4, 1, 4]]]:
            with self.assertRaisesRegex(ValueError, "stratified allocation"):
                training_record.check_strata(np.array(rows), labels)
        for invalid in ([0.1], [-0.5], [True], [], [[0]]):
            with (
                self.subTest(labels=invalid),
                self.assertRaisesRegex(ValueError, "solved mover labels"),
            ):
                training_record.check_strata(np.array([[0]]), invalid)


class ReplayReportTest(unittest.TestCase):
    def test_holdout_ignores_padding_and_rejects_negative_indices(self):
        legal = np.array([[False, True, True], [True, False, True]])
        scores = np.array([[99, 1, 0], [-1, np.nan, 0]])
        with patch.object(training_record, "emit") as emit:
            training_record.report_choices("model", [1, 0], scores, legal)
        emit.assert_called_once_with(
            model_holdout_optimal=1,
            model_holdout_optimal_rate=0.5,
            model_holdout_mean_regret=0.5,
        )
        for moves in ([-1, 0], [3, 0], [0, 0], [1], [True, False], [True, 0]):
            with (
                self.subTest(moves=moves),
                self.assertRaisesRegex(ValueError, "illegal holdout"),
            ):
                training_record.report_choices("model", moves, scores, legal)

    def test_legal_zeros_require_finite_scores_and_a_complete_mask(self):
        scores = np.array([[1.0, -np.inf], [0.0, -1]])
        legal = np.array([[True, False], [True, True]])
        np.testing.assert_array_equal(
            training_record.policy_target(scores, legal), [[1, 0], [1, 0]]
        )
        for invalid in (legal[:1], legal.astype(int), np.ones_like(legal)):
            with self.assertRaises(ValueError):
                training_record.policy_target(scores, invalid)

    def test_prepared_and_indexed_targets_report_the_same_recent_entropy(self):
        targets = np.array([[1, 0], [0.5, 0.5]], np.float32)
        rows = np.array([[1, 1], [1, 0], [0, 0]])
        losses = np.array([100, 1, 2], np.float32)
        with patch.object(replay_metrics, "emit") as emit:
            replay_metrics.report_objective(targets, rows, losses, 2)
            replay_metrics.report_objective(targets[rows], None, losses, 2)
        first, second = emit.call_args_list
        self.assertEqual(first, second)
        entropy = np.log(2) / 4
        self.assertAlmostEqual(first.kwargs["target_entropy"], entropy)
        self.assertAlmostEqual(first.kwargs["jax_recent_kl_plus_mse"], 1.5 - entropy)

    def test_refit_loss_window_matches_whole_batches_of_one_epoch(self):
        self.assertEqual(replay_metrics.loss_window(95, 4), 2)
        self.assertEqual(replay_metrics.loss_window(256, 4), 4)
        for training, steps in ((31, 4), (64, 0)):
            with self.assertRaisesRegex(ValueError, "full training batch"):
                replay_metrics.loss_window(training, steps)
        with self.assertRaisesRegex(ValueError, "different numbers"):
            replay_metrics.report_losses("burn", np.ones(2), np.ones(1), 32)


if __name__ == "__main__":
    unittest.main()
