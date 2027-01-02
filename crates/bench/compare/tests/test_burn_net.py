"""Test the NumPy reference path of burn_net on hand-computed Othello records."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import burn_net
import numpy as np

# The opening for black, then the reply to d3 for white. Squares are row * 8 + column.
OWN = ((28, 35), (36,))
OPPONENT = ((27, 36), (19, 27, 28, 35))
ACTIONS = ((19, 26, 37, 44), (18, 20, 34))
# Each board ties two legal moves below a larger illegal logit.
LOGITS = ({0: 4.0, 19: 1.5, 26: 1.5}, {20: 0.75, 26: 0.5, 34: 0.75, 63: 5.0})
VALUES = (0.75, 0.25)


def network():
    """Double own stones, plus opponent stones moved down one row, in Burn's flat layout."""
    stem, first, second = np.zeros((2, 3, 3)), np.zeros((3, 3)), np.zeros((3, 3))
    stem[0, 1, 1], stem[1, 0, 1] = 1, 0.5
    first[1, 1], second[1, 1] = 1, 2
    policy, value = np.zeros((64, 65)), np.zeros(64)
    policy[28, 19], policy[35, 26], policy[44, 0] = 0.75, 0.5, 4
    policy[36, 20], policy[43, 34], policy[27, 63] = 0.25, 0.75, 5
    value[35] = 0.25
    parts = (stem, first, second, policy, value)
    weights = np.concatenate([part.ravel() for part in parts]).tolist()
    return {"width": 1, "blocks": 1, "weights": weights}


def record():
    features, output = np.zeros((2, 64, 2)), np.zeros((2, 66))
    for row in range(2):
        features[row, OWN[row], 0] = 1
        features[row, OPPONENT[row], 1] = 1
        for slot, logit in LOGITS[row].items():
            output[row, slot] = logit
        output[row, 65] = math.tanh(VALUES[row])
    return {
        "rows": 2,
        "features": features.ravel().tolist(),
        "actions": [list(actions) for actions in ACTIONS],
        "output": output.ravel().tolist(),
    }


class BurnNetTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(
            burn_net, "_load_jax", side_effect=RuntimeError("JAX was loaded")
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def compare(self, batch, **options):
        weights = burn_net.host_parameters(network())
        with contextlib.redirect_stdout(io.StringIO()) as out:
            burn_net.compare(batch, weights, backend="numpy", **options)
        return out.getvalue()

    def run_main(self, document, *flags):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "burn.json"
            path.write_text(json.dumps(document))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                burn_net.main([str(path), "--backend", "numpy", *flags])
        return out.getvalue()

    def test_parameter_layout(self):
        size = 2 * 2 * 9 + 2 * 2 * 2 * 9 + 64 * 2 * 66
        data = {"width": 2, "blocks": 1, "weights": list(range(size))}
        stem, [(first, second)], policy, value = burn_net.host_parameters(data)
        self.assertEqual(stem.shape, (3, 3, 2, 2))
        self.assertEqual(stem[1, 2, 1, 0], 9 + 5)
        self.assertEqual(first[0, 1, 0, 1], 36 + 18 + 1)
        self.assertEqual(second[2, 0, 1, 0], 72 + 9 + 6)
        self.assertEqual(policy[3, 4], 108 + 3 * 65 + 4)
        self.assertEqual(value[5, 0], 108 + 128 * 65 + 5)

    def test_rejects_malformed_parameters(self):
        weights = network()["weights"]
        cases = (
            ({"width": 0}, "invalid width"),
            ({"width": True}, "invalid width"),
            ({"blocks": -1}, "invalid blocks"),
            ({"blocks": 2}, "invalid parameter buffer"),
            ({"weights": weights[:-1]}, "invalid parameter buffer"),
            ({"weights": [*weights, 0.0]}, "invalid parameter buffer"),
            ({"weights": [math.nan, *weights[1:]]}, "non-finite parameter buffer"),
            ({"weights": [1e39, *weights[1:]]}, "non-finite parameter buffer"),
        )
        for index, (change, message) in enumerate(cases):
            with self.subTest(case=index), self.assertRaisesRegex(ValueError, message):
                burn_net.host_parameters({**network(), **change})

    def test_rejects_malformed_batches(self):
        batch = record()
        features, output, second = batch["features"], batch["output"], [18, 20, 34]
        cases = (
            ({"rows": 0}, "invalid rows"),
            ({"rows": 3}, "invalid features"),
            ({"features": features[:-1]}, "invalid features"),
            ({"features": [math.inf, *features[1:]]}, "non-finite features"),
            ({"output": output[:-1]}, "invalid network output"),
            ({"output": [math.nan, *output[1:]]}, "non-finite network output"),
            ({"actions": [second]}, "invalid legal actions"),
            ({"actions": [[], second]}, "empty move set"),
            ({"actions": [[19, 19], second]}, "invalid legal actions"),
            ({"actions": [[65], second]}, "invalid legal actions"),
            ({"ms": [1.0]}, "need cold and warm runs"),
        )
        for index, (change, message) in enumerate(cases):
            with self.subTest(case=index), self.assertRaisesRegex(ValueError, message):
                self.compare({**batch, **change})

    def test_accepts_matching_predictions(self):
        batch = record()
        packed = {"name": "Packed", "output": batch["output"], "ms": [2.0, 1.0]}
        text = self.compare({**batch, "packed": packed})
        self.assertEqual(text.count("different moves 0/2, strict True"), 2)
        self.assertIn("first/median Packed 2.0000/1.0000 ms", text)

    def test_every_graph_result_is_validated(self):
        batch = record()
        graph = {"name": "Burn CUDA Graph", "ms": [3.0, 1.0], "output": batch["output"]}
        self.assertIn(
            "first/median Burn CUDA Graph", self.compare(batch | {"graph": graph})
        )
        for item in (
            None,
            graph | {"upload": 1},
            graph | {"name": ""},
            graph | {"output": []},
            graph | {"ms": [1.0]},
            graph | {"setup_ms": -1},
            graph | {"setup_ms": float("nan")},
            graph | {"setup_ms": True},
        ):
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.compare(batch | {"graph": item})

    def test_packed_upload_is_timed_separately_on_jax(self):
        batch = record()
        batch["ms"] = [2.0, 1.0]
        packed = {"name": "cuDNN", "ms": [5.0, 2.0], "output": batch["output"]}
        batch["packed"] = packed
        batch["graph"] = packed | {"name": "Graph", "ms": [4.0, 9.0], "setup_ms": 123}
        jax = mock.Mock()
        expected = np.reshape(batch["output"], (2, 66))
        times = iter([4.0, 1.0, 5.0, 3.0])

        def time_call(run):
            return next(times), run()

        with (
            mock.patch.object(burn_net, "_load_jax", return_value=(jax, np, None)),
            mock.patch.object(burn_net, "milliseconds", side_effect=time_call),
            mock.patch.object(burn_net, "forward", return_value=expected),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertTrue(burn_net.compare(batch, ()))
        log = output.getvalue()
        self.assertEqual(log.count("JAX first"), 1)
        self.assertIn("setup 123.0000 ms", log)
        self.assertIn("shared JAX executable", log)
        self.assertNotIn("JAX first 5.0000", log)
        self.assertEqual(jax.device_put.call_count, 2)

    def test_ties_pick_the_lowest_legal_slot(self):
        output = np.reshape(record()["output"], (2, 66))
        legal = burn_net.legal_mask(ACTIONS, 2)
        self.assertEqual(burn_net.best_moves(output, legal).tolist(), [19, 20])
        self.assertEqual(output[:, :-1].argmax(-1).tolist(), [0, 63])

    def test_rejects_wrong_predictions(self):
        # Slot 0 is illegal on both boards, and 65 is the value of the first board.
        for slot in (0, 26, 65):
            batch = record()
            batch["output"][slot] += 0.01
            with self.subTest(slot=slot), self.assertRaises(AssertionError):
                self.compare(batch)
        batch = record()
        batch["output"][26] += 1e-5  # Within tolerance, but it breaks the tie.
        with self.assertRaisesRegex(ValueError, "different legal recommendations"):
            self.compare(batch)

    def test_command_line(self):
        document = {**network(), "batches": [record()]}
        text = self.run_main(document)
        self.assertIn("Width 1, blocks 1", text)
        self.assertIn("different moves 0/2, strict True", text)
        document["batches"][0]["output"][26] += 0.01
        with self.assertRaises(AssertionError):
            self.run_main(document)
        text = self.run_main(document, "--diagnose")
        self.assertIn("different moves 1/2, strict False", text)
        self.assertIn("Closest rounding probe", text)
        with self.assertRaisesRegex(ValueError, "missing batches"):
            self.run_main({**document, "batches": []})


class TimingTest(unittest.TestCase):
    def test_latency_gate_verifies_actual_device_and_build(self):
        gpu = {"build": {"debug_assertions": False}, "backend": "gpu"}
        burn_net.check_device(gpu, "gpu", True)
        burn_net.check_device({}, "cpu", False)
        for data, target in [
            (gpu, "cpu"),
            ({}, "cpu"),
            ({"backend": "gpu"}, "gpu"),
            (gpu | {"build": {"debug_assertions": True}}, "gpu"),
        ]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                burn_net.check_device(data, target, True)

    def test_nearest_rank_ignores_cold_time_and_counts_all_warm_runs(self):
        self.assertEqual(burn_net.warm([999, 3, 1]), (2, 3))
        self.assertEqual(burn_net.warm([999, *range(1, 21)]), (10.5, 19))
        self.assertEqual(burn_net.warm([999, *range(1, 22)]), (11, 20))

    def test_only_compare_the_packed_series_at_the_same_repeat_count(self):
        batch = {**record(), "ms": [1] + [50] * 20}
        output = np.reshape(batch["output"], (2, 66))
        observations = [(1, output)] + [(4, output)] * 20
        for times, passes in (
            (None, None),
            ([99] + [4] * 20, True),
            ([1] + [1] * 19, False),
            ([1] + [1] * 18 + [5, 5], False),
            ([1] + [5] * 20, False),
        ):
            with (
                self.subTest(times=times),
                mock.patch.object(
                    burn_net, "_load_jax", return_value=(mock.Mock(), np, None)
                ),
                mock.patch.object(burn_net, "milliseconds", side_effect=observations),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                if times is not None:
                    batch["packed"] = {
                        "name": "CPU",
                        "output": batch["output"],
                        "ms": times,
                    }
                self.assertIs(burn_net.compare(batch, ()), passes)

    def test_latency_check_always_verifies_the_result_against_jax(self):
        for flags in (["--backend", "numpy"], ["--diagnose"]):
            with (
                self.subTest(flags=flags),
                self.assertRaises(SystemExit),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                burn_net.parse_args(["demo", "--require-no-slower", *flags])


class PackedTimingMatrix(unittest.TestCase):
    @staticmethod
    def document(gpu=False):
        small = record()
        batches = []
        for n in (1, 32, 128):
            row = {
                "rows": n,
                "features": (small["features"] * 64)[: n * 128],
                "actions": (small["actions"] * 64)[:n],
                "output": (small["output"] * 64)[: n * 66],
                "ms": [3.0, 2.0],
            }
            row["packed"] = {
                "name": "cuDNN" if gpu else "Winograd",
                "upload": gpu,
                "ms": [2.0, 1.0],
                "output": row["output"],
            }
            batches.append(row)
        return {
            **network(),
            "backend": "gpu" if gpu else "cpu",
            "build": {
                "debug_assertions": False,
                "cuda_fast": gpu,
                "cpu_fast": not gpu,
            },
            "reduce": False,
            "batches": batches,
        }

    def test_check_complete_cpu_and_gpu_exports(self):
        for gpu in (False, True):
            data = self.document(gpu)
            burn_net._check_timing_matrix(data)
            feature = "cuda_fast" if gpu else "cpu_fast"
            for flag in (False, 1, None):
                data["build"][feature] = flag
                with self.subTest(gpu=gpu, flag=flag), self.assertRaises(ValueError):
                    burn_net._check_timing_matrix(data)

    def test_reject_a_missing_repeated_or_reordered_shape(self):
        data = self.document()
        a, b, c = data["batches"]
        for batches in ([a], [a, c], [a, b, b], [a, c, b], [a, b, c, c]):
            with (
                self.subTest(rows=[x["rows"] for x in batches]),
                self.assertRaises(ValueError),
            ):
                burn_net._check_timing_matrix(data | {"batches": batches})

    def test_each_smaller_batch_must_be_a_prefix(self):
        for key, wrong in (("features", 1.0), ("actions", [26, 37])):
            data = self.document()
            data["batches"][1][key][0] = wrong
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                burn_net._check_timing_matrix(data)

    def test_packed_backend_and_upload_must_match_the_timer(self):
        for gpu in (False, True):
            for field, wrong in (
                ("upload", not gpu),
                ("upload", int(gpu)),
                ("upload", None),
                ("name", "Winograd" if gpu else "cuDNN"),
            ):
                data = self.document(gpu)
                data["batches"][2]["packed"][field] = wrong
                with self.subTest(gpu=gpu, field=field), self.assertRaises(ValueError):
                    burn_net._check_timing_matrix(data)

    def test_check_repeat_counts_across_all_shapes_and_paths(self):
        for times in ([0.0, 0.0], [3.0, 2.0, 1.0]):
            data = self.document()
            row = data["batches"][1]
            row["ms"] = row["packed"]["ms"] = times
            with self.assertRaises(ValueError):
                burn_net._check_timing_matrix(data)
        data = self.document()
        data["batches"][0]["packed"]["ms"].append(1.0)
        with self.assertRaises(ValueError):
            burn_net._check_timing_matrix(data)

    def test_old_records_still_replay_without_the_gate(self):
        data = self.document()
        data["batches"] = data["batches"][:1]
        jax = mock.Mock()
        jax.default_backend.return_value = "cpu"
        jax.devices.return_value = [mock.Mock()]
        jax.__version__ = "test"
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.object(burn_net, "_load_jax", return_value=(jax, np, None)),
            mock.patch.object(burn_net, "compare", return_value=True) as compare,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            path = Path(folder) / "subset.json"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "three othello batches"):
                burn_net.main([str(path), "--require-no-slower"])
            compare.assert_not_called()
            jax.device_put.assert_not_called()
            del data["backend"], data["build"]
            path.write_text(json.dumps(data))
            burn_net.main([str(path)])
            compare.assert_called_once()


if __name__ == "__main__":
    unittest.main()
