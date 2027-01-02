"""Test the NumPy check of Burn training records on a hand-written Othello corpus."""

import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

COMPARE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(COMPARE / "training"))

import replay

# Black opens, then white replies to d3. The last position is the holdout. Squares are row * 8 + column.
MOVES = ([], [19], [44, 29, 18, 43, 21, 9])
ROOTS = (
    ((28, 35), (27, 36)),
    ((36,), (19, 27, 28, 35)),
    ((21, 28, 35, 44), (9, 18, 27, 29, 36, 43)),
)
SCORES = (
    {19: 1, 26: 0, 37: -1, 44: 0},
    {18: -1, 20: 0, 34: 1},
    {19: 1, 26: 0, 30: 0, 37: -1, 42: 0, 51: 0},
)
# Stones of the next mover and of the other player after each move of the first two positions.
CHILDREN = (
    ((36,), (19, 27, 28, 35)),
    ((36,), (26, 27, 28, 35)),
    ((27,), (28, 35, 36, 37)),
    ((27,), (28, 35, 36, 44)),
    ((19, 28, 35), (18, 27, 36)),
    ((19, 27, 35), (20, 28, 36)),
    ((19, 27, 28), (34, 35, 36)),
)
CHILD_LABELS = [-1, 0, 1, 0, 1, 0, -1]
# The network copies the mover's stones. A stone on 28 supports move 19, and one on 35 gives value 0.5.
LOGIT, STEP = math.log(2), 0.0005


def planes(boards):
    features = np.zeros((len(boards), 64, 2))
    for i, (own, other) in enumerate(boards):
        features[i, own, 0] = features[i, other, 1] = 1
    return features.reshape(len(boards), 128).tolist()


def weights(logit, extra=None):
    stem, policy, value = np.zeros((2, 3, 3)), np.zeros((64, 65)), np.zeros(64)
    stem[0, 1, 1], policy[28, 19], value[35] = 1, logit, math.atanh(0.5)
    policy[26, 0] = 9  # Slot 0 is illegal on every board.
    if extra:
        policy[35, extra] = 5
    return np.concatenate([part.ravel() for part in (stem, policy, value)]).tolist()


def policy_loss(logit):
    """Average one board with a supported best move and one with three equal logits."""
    return (math.log(math.exp(logit) + 3) - logit + math.log(3)) / 2


def symmetric_leak():
    # Transposing the training child [19, 18] gives this held-out root.
    data = document()
    data["positions"][2] = {
        "moves": [26, 18],
        "values": [[10, 0], [19, 1], [37, -1], [44, 0]],
    }
    data["features"][2] = planes([((26, 28, 35), (18, 27, 36))])[0]
    return data


def value_positions():
    """Independent critic examples, including a forced loss."""
    return [
        {"moves": [19, 18, 17, 20], "values": [[21, 1], [37, 0], [45, 1]]},
        {"moves": [19, 18, 17, 11, 3], "values": [[9, -1], [20, -1], [34, -1]]},
    ]


def document(source="children"):
    policy_rows = np.arange(64).reshape(2, 32) % 2
    if source == "tree":
        boards = ROOTS[:2] + CHILDREN
        labels = [1, 1, *CHILD_LABELS]
        value_rows = np.arange(64).reshape(2, 32) % len(boards)
        predictions = np.array([0.5 if 35 in own else 0.0 for own, _ in boards])
        errors = ((predictions - labels) ** 2)[value_rows].mean(axis=1)
    elif source == "children":
        value_rows = np.arange(64).reshape(2, 32) % 7
        boards, labels, errors = CHILDREN, CHILD_LABELS, (16 / 32, 16.5 / 32)
    else:
        value_rows = policy_rows
        boards, labels, errors = ROOTS[:2], [1, 1], (0.625, 0.625)
    return {
        "width": 1,
        "blocks": 0,
        "weights": weights(LOGIT),
        "first": weights(LOGIT + STEP),
        "final": weights(LOGIT + 2 * STEP),
        "losses": [
            policy_loss(LOGIT) + errors[0],
            policy_loss(LOGIT + STEP) + errors[1],
        ],
        "ms": [3.0, 1.0, 2.0],
        "source": source,
        "positions": [
            {"moves": list(moves), "values": [list(pair) for pair in scores.items()]}
            for moves, scores in zip(MOVES, SCORES, strict=True)
        ],
        "holdout": 1,
        "features": planes(ROOTS),
        "value_features": planes(boards),
        "value_labels": [float(label) for label in labels],
        "policy_batches": policy_rows.tolist(),
        "value_batches": value_rows.tolist(),
        "epsilon": 1e-5,
        "rate": 0.001,
    }


class TrainingTest(unittest.TestCase):
    def setUp(self):
        # A None entry makes every import of JAX or Pgx fail.
        patcher = mock.patch.dict(sys.modules, {"jax": None, "pgx": None})
        patcher.start()
        self.addCleanup(patcher.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, data):
        path = self.folder / "training.json"
        path.write_text(json.dumps(data))
        return str(path)

    def check(self, data):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            replay.main([self.write(data), "--device", "numpy"])
        return dict(line.split("=", 1) for line in out.getvalue().splitlines())

    def assert_rejected(self, data, message):
        with self.assertRaisesRegex(ValueError, message):
            self.check(data)

    def test_rejects_inconsistent_views_and_value_order(self):
        self.assert_rejected({**document(), "augmentation": None}, "augmentation")
        self.assert_rejected({**document(), "value_order": "rounds"}, "child rounds")
        self.assert_rejected({**document(), "value_order": "missing"}, "value order")
        for order in ("rounds", "siblings", "stratified"):
            with self.subTest(order=order):
                self.assert_rejected(
                    {**document("roots"), "value_order": order}, "value order"
                )

    def test_separate_roots_can_include_forced_losses(self):
        data = document("separate")
        rows = value_positions()
        data["value_positions"] = rows
        data["value_features"] = planes(
            [
                ((17, 18, 19, 35), (20, 27, 28, 36)),
                ((36,), (3, 11, 17, 18, 19, 27, 28, 35)),
            ]
        )
        # The estimate on the second board is zero. Flipping its target
        # leaves the squared error unchanged, including in the first batch.
        data["value_labels"][1] = -1
        self.assertEqual(self.check(data)["record_valid"], "True")
        tree = document("tree")
        tree["value_positions"] = rows
        tree["value_features"][:2] = data["value_features"]
        tree["value_labels"][:2] = data["value_labels"]
        self.assertEqual(self.check(tree)["record_valid"], "True")
        self.assert_rejected({**tree, "value_positions": rows[:1]}, "one value")
        self.assert_rejected({**data, "source": "roots"}, "inconsistent separate")
        self.assert_rejected({**data, "value_positions": rows[:1]}, "one value")
        self.assert_rejected({**data, "value_positions": [rows[0]] * 2}, "symmetric")
        for row in data["positions"]:
            rows[0] = row
            self.assert_rejected(data, "overlap policy or evaluation")

    def test_accepts_value_sources(self):
        for source, examples in (("children", 7), ("roots", 2), ("tree", 9)):
            with self.subTest(source=source):
                data = document(source)
                fields = self.check(data)
                expected = {
                    "source": source,
                    "train": "2",
                    "holdout": "1",
                    "value_examples": str(examples),
                    "steps": "2",
                    "epochs": "32",
                    "same_batch_rows": str(source == "roots"),
                    "burn_cold_ms": "3",
                    "burn_warm_median_ms": "1.5",
                    "losses_recomputed": "2",
                    "optimizer_replayed": "False",
                    "burn_holdout_optimal": "1",
                    "burn_holdout_mean_regret": "0",
                    "record_valid": "True",
                }
                self.assertEqual(expected, {key: fields[key] for key in expected})
                for step, loss in enumerate(data["losses"]):
                    observed = float(fields[f"numpy_loss_{step}"])
                    self.assertAlmostEqual(observed, loss, places=6)
                self.assertAlmostEqual(
                    float(fields["first_step_max_change"]), STEP, places=6
                )

    def test_grades_the_final_weights(self):
        fields = self.check({**document(), "final": weights(LOGIT, extra=37)})
        self.assertEqual(fields["burn_holdout_optimal"], "0")
        self.assertEqual(fields["burn_holdout_mean_regret"], "2")

    def test_both_backends_reject_uninformative_policy_roots_before_replay(self):
        from training_record import training_count

        for index in (0, 2):
            data = document()
            position = data["positions"][index]
            position["values"] = [[a, -1] for a in SCORES[index]]
            with (
                self.subTest(index=index),
                self.assertRaisesRegex(ValueError, f"position {index} has no distinct"),
            ):
                training_count(data)
        # A separate critic can train on forced losses, including tree roots.
        for source in ("tree", "separate"):
            data = document(source)
            data["value_positions"] = value_positions()
            self.assertEqual(training_count(data), 2)

    def test_weight_layout_preserves_the_sign_of_zero(self):
        from training_record import flatten, load_weights

        data = document()
        data["weights"][0] = -0.0
        _, flat = load_weights(data, "weights")
        self.assertTrue(np.signbit(flat[0]))

        def changed(params):
            result = flatten(params)
            result[0] = 0.0
            return result

        with self.assertRaisesRegex(ValueError, "round trip"):
            load_weights(data, "weights", flatten=changed)

    def test_rounding_one_head_leaves_the_other_head_unchanged(self):
        import burn_net

        params = burn_net.host_parameters(document())
        # Make both heads read the same hidden feature. The perturbation
        # survives f32 but rounds away at ten fraction bits.
        x = np.zeros((1, 8, 8, 2))
        x[0, 3, 4, 0] = 1.0 + 2**-12
        params[2][28, 19] = params[3][28, 0] = 1
        full = burn_net.reference(params, x)
        policy = burn_net.reference(params, x, ("head",))
        value = burn_net.reference(params, x, ("value",))
        self.assertEqual(policy[0, 19], 1.0)
        self.assertNotEqual(policy[0, 19], full[0, 19])
        self.assertEqual(policy[0, -1], full[0, -1])
        self.assertEqual(value[0, 19], full[0, 19])
        self.assertAlmostEqual(value[0, -1], math.tanh(1.0))

    def test_rejects_wrong_positions(self):
        cases = (
            (0, {"moves": [0]}, "position 0: illegal move at ply 0"),
            (1, {"moves": [64]}, "position 1: illegal pass at ply 0"),
            (1, {"moves": [True]}, "invalid move in position 1"),
            (1, {"values": [[18, -1], [20, 0]]}, "wrong legal moves at position 1"),
            (0, {"values": [[19, 1], [20, 0]]}, "wrong legal moves at position 0"),
            (1, {"values": [[20, 0], [18, -1], [34, 1]]}, "slot order at position 1"),
            (1, {"values": [[18, 2], [20, 0], [34, 1]]}, "invalid score in position 1"),
            (1, {"values": [[18, 0], [20, 0], [34, 0]]}, "position 1 has no distinct"),
            (1, {"values": [[18, 0], [20, 0], [34, 1]]}, "value_labels: 1 differences"),
        )
        for index, change, message in cases:
            with self.subTest(index=index, change=change):
                data = document()
                data["positions"][index].update(change)
                self.assert_rejected(data, message)

    def test_rejects_wrong_rows(self):
        data = document()
        swapped = data["value_features"]
        swapped[0], swapped[1] = swapped[1], swapped[0]
        self.assert_rejected(data, "value_features: .* first at \\(0,")
        data = document()
        data["features"][2][0] = 1.0
        self.assert_rejected(data, "features: 1 differences from NumPy, first at \\(2,")
        data = document()
        data["value_labels"] = [-label for label in data["value_labels"]]
        self.assert_rejected(data, "value_labels: 4 differences")

    def test_rejects_leaks_from_children_and_transpositions(self):
        self.assert_rejected(
            symmetric_leak(), "position 2 overlaps the training positions"
        )
        # White's reply to d3 is a child of the second training position.
        data = document()
        data["positions"][2] = {
            "moves": [19, 18],
            "values": [[17, 0], [26, 1], [37, 0], [44, -1]],
        }
        data["features"][2] = planes([CHILDREN[4]])[0]
        self.assert_rejected(data, "position 2 overlaps the training positions")
        data["positions"][2] = data["positions"][0]
        data["features"][2] = data["features"][0]
        self.assert_rejected(data, "1 positions are in both splits")

    def test_rejects_wrong_batches(self):
        def change(key, row, column, value):
            data = document()
            data[key][row][column] = value
            return data

        for key, size in (("policy_batches", 2), ("value_batches", 7)):
            with self.subTest(key=key):
                self.assert_rejected(change(key, 0, 0, size), f"{key} has indices")
                self.assert_rejected(change(key, 1, 0, -1), f"{key} has indices")
                self.assert_rejected(change(key, 0, 0, 1), f"{key} repeats a row")
        data = document()
        data["value_batches"].pop()
        self.assert_rejected(data, "different lengths")
        data = document("roots")
        data["value_batches"][0].reverse()
        self.assert_rejected(data, "same row indices")

    def test_epochs_drop_only_a_partial_batch(self):
        import replay_numpy

        self.assertEqual(replay_numpy.count_epochs(3, 50), 2)
        self.assertEqual(replay_numpy.count_epochs(16, 512), 1)
        with self.assertRaisesRegex(ValueError, "whole epochs"):
            replay_numpy.count_epochs(15, 512)

    def test_labels_the_recorded_backend_and_reports_a_stationary_fit(self):
        base = document()
        fields = self.check(
            {
                **base,
                "trainer": "Winograd",
                "preparation_ms": 1.25,
                "final": base["weights"],
            }
        )
        self.assertEqual(fields["winograd_cold_ms"], "3")
        self.assertEqual(fields["preparation_ms"], "1.25")
        self.assertEqual(fields["final_unchanged"], "True")
        self.assertNotIn("burn_cold_ms", fields)

    def test_reports_cudnn_math_and_reproducibility_when_available(self):
        base = {**document(), "trainer": "cuDNN"}
        old = self.check(base)
        self.assertEqual(old["math"], "unspecified")
        self.assertNotIn("repeat_weights_max_spread", old)
        tiled = self.check({**base, "math": "fma", "filter_gradient": "tiled"})
        self.assertEqual(tiled["filter_gradient"], "tiled")
        rows = self.check({**base, "math": "winograd-rows", "filter_gradient": "rows"})
        self.assertEqual(rows["filter_gradient"], "rows")
        tiles = self.check(
            {**base, "math": "winograd-tiles", "filter_gradient": "rows"}
        )
        self.assertEqual(tiles["math"], "winograd-tiles")
        board = self.check({**base, "math": "fma-board", "filter_gradient": "tiled"})
        self.assertEqual(board["math"], "fma-board")
        for mode, kernel in (
            ("winograd-rows", "cuDNN"),
            ("winograd-tiles", "tiled"),
            ("winograd", "rows"),
            ("fma-board", "cuDNN"),
        ):
            self.assert_rejected(
                {**base, "math": mode, "filter_gradient": kernel},
                "invalid filter gradient",
            )
        for mode in ("fma", "tf32", "fma-auto", "tf32-auto", "winograd"):
            data = {**base, "math": mode, "repeat_weights_max_spread": 0}
            fields = self.check(data)
            self.assertEqual(fields["math"], mode)
            self.assertEqual(fields["repeat_weights_max_spread"], "0")

    def test_rejects_wrong_fits(self):
        base = document()
        first, second = base["losses"]
        cases = (
            ({"losses": [first + 0.01, second]}, "loss 0 does not match"),
            ({"losses": [first, second + 0.01]}, "loss 1 does not match"),
            ({"losses": [first]}, "invalid losses"),
            ({"losses": [first, math.nan]}, "non-finite losses"),
            ({"weights": base["weights"][:-1]}, "invalid parameter buffer"),
            ({"final": [math.inf, *base["final"][1:]]}, "non-finite parameter buffer"),
            ({"first": weights(LOGIT + 0.002)}, "the first step moved a weight"),
            ({"trainer": "unknown"}, "invalid trainer"),
            ({"shuffle_seed": -1}, "shuffle_seed"),
            ({"shuffle_seed": False}, "shuffle_seed"),
            ({"shuffle_seed": 2**64}, "shuffle_seed"),
            ({"init_seed": -1}, "init_seed"),
            ({"init_seed": True}, "init_seed"),
            ({"init_seed": 2**64}, "init_seed"),
            ({"math": "fma"}, "invalid convolution math mode"),
            ({"trainer": "cuDNN", "math": "bad"}, "invalid convolution math mode"),
            ({"filter_gradient": "tiled"}, "invalid filter gradient"),
            (
                {"trainer": "cuDNN", "filter_gradient": "tiled", "math": "tf32"},
                "invalid filter gradient",
            ),
            ({"repeat_weights_max_spread": math.inf}, "invalid weight spread"),
            ({"repeat_weights_max_spread": True}, "invalid weight spread"),
            ({"preparation_ms": -0.01}, "invalid preparation time"),
            ({"ms": [1.0]}, "need cold and warm runs"),
            ({"ms": [1.0, -1.0]}, "invalid times"),
            ({"holdout": 0}, "invalid holdout"),
            ({"holdout": 3}, "holdout leaves no training positions"),
            ({"source": "leaves"}, "source must be roots, children, tree, or separate"),
            ({"source": "separate"}, "inconsistent separate"),
            ({"rate": 0.002}, "recorded learning rate"),
        )
        for index, (change, message) in enumerate(cases):
            with self.subTest(case=index):
                self.assert_rejected({**base, **change}, message)

    def test_script_starts_without_jax(self):
        stubs = self.folder / "stubs"
        stubs.mkdir()
        for name in ("jax", "pgx"):
            (stubs / f"{name}.py").write_text(f"raise RuntimeError('{name} loaded')\n")
        path = os.pathsep.join([str(stubs), str(COMPARE / "python")])
        script = str(COMPARE / "training" / "replay.py")
        result = subprocess.run(
            [sys.executable, script, self.write(document()), "--device", "numpy"],
            env={**os.environ, "PYTHONPATH": path},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("record_valid=True", result.stdout)

    def test_jax_options_reach_only_the_jax_path(self):
        options = ["--profile", "--adam-default", "--precision", "highest"]
        options += ["--export", "weights.json"]
        run = mock.Mock()
        with mock.patch.dict(sys.modules, replay_jax=types.SimpleNamespace(run=run)):
            replay.main(["training.json", "--device", "gpu", *options])
        args = run.call_args.args[0]
        self.assertEqual((args.device, args.precision), ("gpu", "highest"))
        self.assertTrue(args.profile and args.adam_default)
        self.assertEqual(args.export, Path("weights.json"))
        for flags in (options[:1], options[1:2], options[2:4], options[4:]):
            with (
                self.subTest(flags=flags),
                contextlib.redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit),
            ):
                replay.parse_args(["training.json", "--device", "numpy", *flags])
            self.assertIn(
                "need a JAX fit" if flags[0] != "--export" else "requires a fit",
                err.getvalue(),
            )


if __name__ == "__main__":
    unittest.main()
