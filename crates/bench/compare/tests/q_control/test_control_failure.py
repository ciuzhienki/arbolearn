"""Failed control gates preserve numerical evidence without partial results."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import control
import control_report
import control_results as results
from control_failure import InvalidValue, NumericalMismatch


def record():
    return {
        "values": [[2.0], [3.0, 4.0]],
        "losses": [1.0, 0.8, 0.6],
        "times_ns": [1],
    }


def problem(spec):
    return {"live": [0, 2], "legal": [[1], [], [2, 0]], "spec": spec}


class FailureEvidence(unittest.TestCase):
    def test_worker_exit_preserves_old_report_only_under_a_fresh_name(self):
        previous = {"peer": "jax", "pair_unit": "process", "results": {"old": True}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gate.json"
            path.write_text(json.dumps(previous))
            args = control.options(["bin", "--gate", "--json", str(path)])
            with (
                patch.object(
                    control, "compare", side_effect=RuntimeError("worker exit")
                ),
                self.assertRaisesRegex(RuntimeError, "worker exit") as error,
            ):
                control.execute(args)
            self.assertFalse(path.exists())
            (backup,) = path.parent.iterdir()
            self.assertEqual(json.loads(backup.read_text()), previous)
            self.assertIn(str(backup), error.exception.__notes__[0])

            path.write_text(json.dumps(previous))
            with control_report.output_file(args):
                self.assertFalse(path.exists())
                control_report._publish(path, previous | {"results": {}})
            self.assertEqual(json.loads(path.read_text())["results"], {})
            self.assertEqual(set(path.parent.iterdir()), {path, backup})

    def test_output_cannot_move_unrelated_files_or_alias_an_input(self):
        previous = '{"peer":"jax","pair_unit":"process","results":{}}'
        with tempfile.TemporaryDirectory() as folder:
            program = Path(folder) / "binary"
            program.write_text(previous)
            alias = program.with_name("link")
            alias.hardlink_to(program)
            target = program.with_name("old.json")
            target.write_text(previous)
            symlink = program.with_name("pointer")
            symlink.symlink_to(target)
            unrelated = program.with_name("other.json")
            unrelated.write_text('{"results":{"other":true}}')
            for path in (program, alias, symlink, unrelated):
                contents = path.read_bytes()
                for worker in ([str(program)], ["bin", "--reference", str(program)]):
                    args = control.options([*worker, "--gate", "--json", str(path)])
                    with (
                        self.subTest(path=path, worker=worker),
                        self.assertRaises(ValueError),
                        control_report.output_file(args),
                    ):
                        self.fail("accepted an unsafe output")
                self.assertEqual(path.read_bytes(), contents)
            self.assertTrue(symlink.is_symlink())
            self.assertTrue(alias.samefile(program))

    def test_failed_publication_leaves_no_partial_output(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gate.json"
            with self.assertRaises(ValueError):
                control_report._publish(path, {"results": [1.0, float("nan")]})
            self.assertFalse(list(path.parent.iterdir()))
            with (
                patch.object(Path, "replace", side_effect=PermissionError()),
                self.assertRaises(PermissionError),
            ):
                control_report._publish(path, {"results": {}})
            self.assertFalse(list(path.parent.iterdir()))

    def test_gate_replaces_stale_success_and_reraises_after_partial_run(self):
        private = "/private/do-not-serialize"
        execution = {
            "workers": 2,
            "program_sha256": "a" * 64,
            "jax_worker_sha256": "b" * 64,
            "reference_sha256": private,
            "cubecl_environments": {"rust": private},
        }
        digests = []

        def run(spec, args):
            self.assertFalse(hasattr(args, "gate_replay"))
            header = {
                "problem": problem(spec | {"gamma": private, "rate": 0.004}),
                "host_head": [2, 3],
                "weights": [0.5, 1.0],
                "build": {"debug_assertions": False, "path": private},
                "backend": "cpu",
            }
            with patch.object(control, "read", return_value=header):
                control.header(None, "rust", spec, args)
            metadata = control.replay_metadata(header)
            digests.append(metadata["replay_sha256"])
            if spec["task"] == "lake":
                return {
                    **metadata,
                    "infer": {"gap": {"max_abs_q": 0.0}},
                    "train": {
                        "gap": {"max_abs_q": 1e-6, "max_abs_loss": 0.0, "raw": private},
                        "rust": record(),
                    },
                    "weight_gap": {"online": 1e-6, "target": 0.0},
                }
            peer = record()
            peer["values"][1] = [3.02, 4.2]
            peer["losses"] = [1.00002, 0.9, 0.8]
            results.compare_results(
                record(), peer, header["problem"], "train", check_trace=args.check_trace
            )

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(control, "configure", return_value=execution),
            patch.object(control, "sm_clock", return_value=contextlib.nullcontext()),
            patch.object(control, "accelerator", return_value=private),
            patch.object(control, "run", run),
            patch.object(control, "ready_times", return_value={}),
            patch.object(control, "sampling_summary", return_value={}),
            patch.object(control_report, "print_trial"),
            patch.object(control, "evaluate") as evaluate,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            path = Path(folder) / "gate.json"
            path.write_text(
                '{"peer":"jax","pair_unit":"process","results":{"stale":true}}'
            )
            args = control.options(
                [
                    private,
                    "--gate",
                    "--steps",
                    "3",
                    "--jax-powi",
                    "--jax-static",
                    "--no-jax-compact",
                    "--order-seed",
                    "123",
                    "--json",
                    str(path),
                ]
            )
            with self.assertRaises(AssertionError):
                control.execute(args)
            evaluate.assert_not_called()
            self.assertFalse(hasattr(args, "gate_replay"))
            raw = path.read_text()
        self.assertNotIn(private, raw)
        self.assertNotIn(folder, raw)
        self.assertNotIn("times_ns", raw)
        report = json.loads(raw)
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["complete"])
        self.assertNotIn("results", report)
        self.assertNotIn("gates", report)
        self.assertEqual(report["spec"]["task"], "cliff")
        self.assertEqual(report["spec"]["rate"], 0.004)
        self.assertNotIn("gamma", report["spec"])
        config = report["configuration"]
        self.assertTrue(config["jax_powi"])
        self.assertTrue(config["jax_static"])
        self.assertFalse(config["jax_compact"])
        self.assertEqual(config["order_seed"], 123)
        self.assertEqual(report["program_sha256"], "a" * 64)
        self.assertEqual(report["jax_worker_sha256"], "b" * 64)
        self.assertEqual(report["replay_sha256"], digests[1])
        done = report["completed_cases"]["lake-double-41"]
        self.assertEqual(done["replay_sha256"], digests[0])
        self.assertEqual(done["train"]["max_abs_q"], 1e-6)
        self.assertEqual(done["weight_gap"]["online"], 1e-6)
        detail = report["failure"]
        self.assertEqual(detail["operation"], "train")
        self.assertEqual(detail["field"], "values")
        self.assertEqual(detail["index"], 1)
        self.assertEqual((detail["state"], detail["action"]), (2, 2))
        self.assertEqual((detail["actual"], detail["reference"]), (3.0, 3.02))
        loss = detail["first_loss_mismatch"]
        self.assertEqual((loss["index"], loss["step"]), (1, 2))
        self.assertEqual((loss["actual"], loss["reference"]), (0.8, 0.9))
        self.assertAlmostEqual(loss["tolerance"], 5e-6 + 5e-5 * 0.9)

    def test_loss_and_inference_retain_the_first_out_of_tolerance_index(self):
        for operation in ("infer", "train"):
            left, right = record(), record()
            if operation == "infer":
                left["losses"] = right["losses"] = []
                right["values"][1][-1] += 0.01
            else:
                right["losses"][-1] += 0.01
            with (
                self.subTest(operation=operation),
                self.assertRaises(NumericalMismatch) as failure,
            ):
                results.compare_results(
                    left, right, problem({"steps": 3}), operation, check_trace=True
                )
            detail = failure.exception.detail
            self.assertEqual(detail["operation"], operation)
            self.assertEqual(detail["index"], 2)
            self.assertEqual(detail.get("step"), 3 if operation == "train" else None)

    def test_model_failure_keeps_reference_fingerprint_without_paths_or_arrays(self):
        def run(spec, args):
            weights = {"online": [2.0, 3.0], "target": [1.0, 4.0]}
            results.compare_weights(weights, weights | {"target": [1.0, 5.0]}, 2)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gate.json"
            args = control.options(
                [
                    "bin",
                    "--gate",
                    "--reference",
                    "/private/ref",
                    "--json",
                    str(path),
                ]
            )
            output = {"results": {}, "reference_sha256": "c" * 64}
            with self.assertRaises(AssertionError):
                control_report.checked_trial(run, {}, args, output)
            raw = path.read_text()
        report = json.loads(raw)
        self.assertNotIn("/private", raw)
        self.assertEqual(report["reference_sha256"], "c" * 64)
        self.assertEqual(report["failure"]["field"], "target")
        self.assertEqual(report["failure"]["index"], 1)
        self.assertEqual(report["failure"]["reference"], 5.0)

    def test_asymmetric_tolerance_still_uses_the_reference_magnitude(self):
        left, right = record(), record()
        # Between atol + rtol * left and atol + rtol * right.
        right["losses"][0] = 1.000055001
        replay = problem({"steps": 3})
        results.compare_results(left, right, replay, "train", check_trace=True)
        with self.assertRaises(NumericalMismatch) as failure:
            results.compare_results(right, left, replay, "train", check_trace=True)
        detail = failure.exception.detail
        self.assertEqual(detail["step"], 1)
        self.assertEqual(detail["reference"], 1.0)
        self.assertGreater(detail["abs_difference"], detail["tolerance"])

    def test_invalid_loss_is_strict_json_and_identifies_the_worker(self):
        for bad, expected in [
            (float("inf"), "inf"),
            (float("nan"), "nan"),
            (None, None),
            (-1.0, -1.0),
        ]:
            data = record()
            data["losses"][1] = bad
            with self.subTest(bad=bad), self.assertRaises(InvalidValue) as failure:
                results.validate(data, problem({"steps": 3}), "train", 1, worker="jax")
            evidence = json.loads(json.dumps(failure.exception.detail, allow_nan=False))
            self.assertEqual(evidence["worker"], "jax")
            self.assertEqual(evidence["actual"], expected)
            self.assertEqual(evidence["step"], 2)

    def test_repeat_drift_is_distinct_from_a_peer_mismatch(self):
        first = record()
        q = results.validate(first, problem({"steps": 3}), "train", 1)
        repeats = results.Repeats(first, q, check=True, worker="jax")
        later = record()
        later["losses"][1] = 0.7
        with self.assertRaisesRegex(NumericalMismatch, "unstable") as failure:
            repeats.observe(later, q)
        self.assertEqual(failure.exception.detail["comparison"], "within_worker")
        self.assertEqual(failure.exception.detail["worker"], "jax")
        self.assertEqual(failure.exception.detail["step"], 2)

    def test_diagnostic_and_write_error_both_preserve_assertion(self):
        def run(spec, args):
            results.compare_weights({"online": [1.0]}, {"online": [2.0]}, 1)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "diagnostic.json"
            args = control.options(["bin", "--check-trace", "--json", str(path)])
            with self.assertRaises(AssertionError):
                control_report.checked_trial(run, {}, args, {"results": {}})
            self.assertFalse(path.exists())
            args = control.options(["bin", "--gate", "--json", folder])
            with self.assertRaises(NumericalMismatch) as failure:
                control_report.checked_trial(run, {}, args, {"results": {}})
            self.assertIn(
                "Could not save numerical gate evidence.", failure.exception.__notes__
            )
