"""Host-only checks, including a simulated pair with a corrupted update."""

import io
import json
import math
import sys
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel
from _fixture import group_rows
from archive import _audit

MEMORY = {"peak_mib": 10, "resident_mib": 8, "anonymous_mib": 4, "anon_huge_mib": 0}


def replay(objective="ce", shape="tiny"):
    b, d, h, c = panel.SHAPES[shape]
    n = 16 * b
    data = np.random.default_rng(29).uniform(-1, 1, (n + 512, d)).astype("f")
    labels = np.full((n + 512, c), float(objective in ("soft", "joint")), dtype="f")
    labels[:, 0] = 7
    if objective == "joint":
        labels[:, (c + 1) // 2 :] = -2
    return {
        "spec": {
            "objective": objective,
            "shape": [b, d, h, c],
            "seed": 41,
            "rate": 0.004,
        },
        "backend": "cpu",
        "packed_schedule": False,
        "build": {"debug_assertions": False, "checked_gradients": True},
        "train": list(zip(data[:n], labels[:n], strict=True)),
        "eval_x": data[n:],
        "eval_y": labels[n:],
        "weights": np.zeros((d + 1) * h + (h + 1) * c, "f"),
    }


def recording(width, objective="ce"):
    data = replay(objective)
    data["spec"]["group"] = True
    data.update(
        backend="gpu",
        packed_schedule=True,
        gradient_graph=False,
        rolling_width=width,
        setup_ns=100,
    )
    data["build"].update(
        cube_blas=True, eager_cuda=True, cube_adam=True, row_losses=True
    )
    return data


def simulate(audit=False, width=8, gradient=False, columns=False, *, legacy=False):
    data = recording(width)
    data["gradient_graph"] = gradient
    digest, arrays = panel.fixture(data)
    args = ["panel.py", "worker", "ce", "tiny", "--cuda", "--group"]
    args.extend(["--pairs", "2", "--repeat", "2"])
    if width is not None:
        args.extend(["--rolling", str(width)])
    if columns:
        data["build"]["packed_columns"] = True
        args.append("--columns")
    if gradient:
        args.append("--gradient")
    if audit:
        args.append("--powi")
    if legacy:
        args.append("--legacy-exit")
    programs = []

    def process(command, **kwargs):
        if command[0] != sys.executable:
            programs.append(command)
        return nullcontext(SimpleNamespace())

    def request(worker, command):
        if isinstance(command, dict):
            if command == data["spec"]:
                return data
            return {
                "backend": "gpu",
                "boundary": "group",
                "precision": "highest",
                "x64": False,
                "jit": True,
                "checked_gradients": True,
                "fixture": digest,
                "jax": "test",
                "setup_ns": 200,
                "powi": command["powi"],
            }
        steps, count, _ = command
        return {
            "params": arrays[0],
            "scores": np.zeros_like(arrays[-1]),
            "times_ns": [100] * count,
            "traces": np.full((count, steps), math.log(3)),
        }

    output = io.StringIO()
    memory = MEMORY | {"gpu_resident_mib": 20}
    with (
        patch.dict(panel.os.environ),
        patch.object(sys, "argv", args),
        patch.object(
            panel.cfg, "configure", return_value={"workers": 2, "affinity": None}
        ),
        patch.object(panel.cfg, "check_programs"),
        patch.object(panel.cfg, "process", process),
        patch.object(panel.cfg, "call", request),
        patch.object(panel, "accelerator", return_value=None),
        patch.object(panel, "memory", return_value=memory),
        patch.object(panel, "sm_clock", return_value=nullcontext(lambda: 1500)),
        redirect_stdout(output),
    ):
        status = panel.main()
    return json.loads(output.getvalue()), status, programs


class Protocol(unittest.TestCase):
    def test_initial_reductions_and_fixture_identity(self):
        for objective in panel.OBJECTIVES:
            for shape in panel.SHAPES:
                with self.subTest(objective=objective, shape=shape):
                    data = replay(objective, shape)
                    spec = data["spec"]
                    digest, arrays = panel.rust_header(data, spec, "cpu")
                    c = spec["shape"][-1]
                    expected = 49 / c if objective == "mse" else math.log(c)
                    if objective == "joint":
                        expected = math.log((c + 1) // 2) + 4
                    self.assertAlmostEqual(panel.initial_loss(spec, arrays), expected)
                    data["train"].reverse()
                    self.assertNotEqual(digest, panel.fixture(data)[0])

    def test_joint_checks_each_label_block_and_requires_eager_training(self):
        data = recording(None, "joint")
        panel.rust_header(data, data["spec"], "gpu")
        for gradient, width in ((True, None), (False, 8)):
            bad = data | {"gradient_graph": gradient, "rolling_width": width}
            with self.assertRaisesRegex(ValueError, "joint"):
                panel.rust_header(bad, data["spec"], "gpu", gradient, width)
        for labels in ([7, 0, 1], [1, 1, 7], [7, 7, 0], [7, 1, np.nan]):
            bad = deepcopy(data)
            bad["eval_y"][0] = labels
            with self.assertRaises(ValueError):
                panel.fixture(bad)

    def test_joint_quality_excludes_regression_from_decisions_only(self):
        labels = np.array([[7, 1, 11], [7, 1, -2]])
        params = np.zeros(1)
        records = {
            key: {"params": params, "scores": scores, "traces": [[]]}
            for key, scores in (
                ("rust", [[2, 0, 9], [2, 0, 9]]),
                ("jax", [[0, 2, 9], [2, 0, 15]]),
            )
        }
        report = panel.verify(records, params, labels, "joint", 0, 1, None)
        quality = report["rust"]["quality"]
        self.assertAlmostEqual(quality["ce"], math.log1p(math.exp(-2)) + 0.25)
        self.assertEqual(quality["accuracy"], 1)
        self.assertEqual(quality["mae"], 6.5)
        self.assertAlmostEqual(quality["rmse"], math.sqrt(62.5))
        self.assertEqual(report["disagreements"], 1)
        self.assertEqual(report["gap"]["scores"]["max_abs"], 6)

    def test_bad_replays_and_wrong_backend(self):
        data = replay()
        for invalid in (
            {"weights": data["weights"][1:]},
            {"weights": data["weights"] + np.nan},
            {"eval_y": data["eval_y"] * 0},
            {"eval_x": data["eval_x"].astype(str)},
            {"backend": "gpu"},
            {"packed_schedule": True},
            {"build": {"debug_assertions": True, "checked_gradients": True}},
        ):
            with self.assertRaises(ValueError):
                panel.rust_header(data | invalid, data["spec"], "cpu")
        data["eval_x"][0] = data["train"][0][0]
        with self.assertRaisesRegex(ValueError, "overlap"):
            panel.fixture(data)

    def test_precision_dispatch_and_checked_updates(self):
        info = {
            "boundary": "step",
            "backend": "cpu",
            "precision": "highest",
            "x64": False,
            "jit": True,
            "cpu_async": False,
            "checked_gradients": True,
            "fixture": "inputs",
            "powi": False,
        }
        panel.jax_header(info, "cpu", False, "inputs", "step")
        for key, value in {
            "boundary": "group",
            "backend": "gpu",
            "precision": "high",
            "x64": True,
            "jit": False,
            "cpu_async": True,
            "checked_gradients": False,
            "fixture": "other",
            "powi": True,
        }.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                panel.jax_header(info | {key: value}, "cpu", False, "inputs", "step")

    def test_group_preserves_the_fixture_and_starts_at_update_two(self):
        data = replay()
        identity, _ = panel.fixture(data)
        data["spec"]["group"] = True
        with self.assertRaisesRegex(ValueError, "resident"):
            panel.rust_header(data, data["spec"], "cpu")
        data["packed_schedule"] = True
        self.assertEqual(identity, panel.rust_header(data, data["spec"], "cpu")[0])
        data["spec"]["group"] = False
        with self.assertRaisesRegex(ValueError, "group"):
            panel.fixture(data)
        x = np.arange(16, dtype=np.float32)
        clock = np.arange(1, 130, dtype=np.float32)
        schedule = np.stack((clock, -clock), axis=-1)
        for steps in (2, 17, 33, 129):
            features, targets, rates = group_rows(x, -x, schedule, steps)
            np.testing.assert_array_equal(features, np.arange(1, steps) % 16)
            np.testing.assert_array_equal(targets, -features)
            np.testing.assert_array_equal(rates, schedule[1:steps])
            plain = group_rows(x, -x, None, steps)
            np.testing.assert_array_equal(plain, (features, targets))

    def test_recorded_gradient_requires_an_explicit_device_and_matching_header(self):
        data = replay()
        spec = data["spec"]
        data["gradient_graph"] = True
        with self.assertRaisesRegex(ValueError, "recording mode"):
            panel.rust_header(data, spec, "cpu")
        with self.assertRaisesRegex(ValueError, "CUDA recording"):
            panel.rust_header(data, spec, "cpu", True)
        data["backend"] = "gpu"
        data["build"].update(
            cube_blas=True, eager_cuda=True, cube_adam=True, row_losses=True
        )
        digest, _ = panel.rust_header(data, spec, "gpu", True)
        self.assertEqual(digest, panel.fixture(data)[0])
        data["rolling_width"] = None
        self.assertEqual(digest, panel.rust_header(data, spec, "gpu", True)[0])
        for name in ("cube_adam", "row_losses", "cube_blas", "eager_cuda"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                panel.rust_header(
                    data | {"build": data["build"] | {name: False}}, spec, "gpu", True
                )

    def test_rolling_cli_rejects_invalid_modes_before_launch(self):
        valid = ["--cuda", "--group", "--rolling", "8"]
        invalid = ("0", "-1", "3", "17", "33", "64", "2.5")
        for objective, flags in (
            ("joint", valid),
            ("joint", ["--cuda", "--gradient"]),
            ("ce", valid[1:]),
            ("ce", valid[:1] + valid[2:]),
            ("ce", valid + ["--gradient"]),
            *(("ce", valid[:-1] + [n]) for n in invalid),
        ):
            argv = ["panel.py", "worker", objective, "tiny", *flags]
            with (
                self.subTest(argv=argv),
                patch.object(sys, "argv", argv),
                patch.object(panel, "execute") as execute,
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as failure,
            ):
                panel.main()
            self.assertEqual(failure.exception.code, 2)
            execute.assert_not_called()

    def test_rolling_header_requires_exact_width_and_packed_cuda(self):
        for width in (1, 2, 4, 8, 16, 32):
            data = recording(width)
            spec = data["spec"]
            self.assertEqual(
                panel.rust_header(data, spec, "gpu", rolling=width)[0],
                panel.fixture(data)[0],
            )
        data = recording(1)
        spec = data["spec"]
        for invalid in (
            {"backend": "cpu"},
            {"gradient_graph": True},
            {"packed_schedule": False},
            *({"rolling_width": value} for value in (None, True, 1.0, 2, "1")),
            *(
                {"build": data["build"] | {field: False}}
                for field in ("cube_adam", "row_losses", "cube_blas", "eager_cuda")
            ),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                panel.rust_header(data | invalid, spec, "gpu", rolling=1)
        with self.assertRaises(ValueError):
            panel.rust_header(data, spec, "gpu")
        with self.assertRaises(ValueError):
            panel.rust_header(data, spec, "gpu", True, 1)
        del data["gradient_graph"]
        with self.assertRaises(ValueError):
            panel.rust_header(data, spec, "gpu", rolling=1)

    def test_archive_accepts_null_and_missing_width_without_rolling(self):
        for gradient in (False, True):
            report, status, programs = simulate(width=None, gradient=gradient)
            self.assertEqual(status, 0, report.get("error"))
            self.assertEqual(programs[0][1:], ["--gradient"] if gradient else [])
            _audit.validate(report, status)
            self.assertIsNone(report.pop("rolling_width"))
            self.assertIs(report["execution"].pop("gradient_graph", False), gradient)
            for trial in report["trials"]:
                self.assertIsNone(trial.pop("rolling_width"))
                del trial["packed_schedule"]
                del trial["first_call_ns"]
                if not gradient:
                    del trial["gradient_graph"]
            _audit.validate(report, status)

    def test_rolling_worker_and_archive(self):
        for audit in (False, True):
            report, status, programs = simulate(audit)
            self.assertEqual(status, 0, report.get("error"))
            self.assertEqual(
                programs, [[Path("worker").resolve(), "--rolling", "8"]] * 2
            )
            self.assertEqual(report["rolling_width"], 8)
            self.assertEqual(report["rust_update"], "Sequence::finish")
            self.assertEqual(report["timing"], "audit_only" if audit else "descriptive")
            self.assertEqual("paired" in report, not audit)
            _audit.validate(report, status)
            for key, value in _audit.derived(report).items():
                self.assertEqual(report[key], value)

    def test_archive_rejects_inconsistent_recordings(self):
        report, status, _ = simulate()
        for path, value in (
            (("rust_update",), "fit_prepared"),
            (("execution", "rolling_width"), 4),
            (("execution", "gradient_graph"), True),
            (("rolling_width",), None),
            (("spec", "group"), False),
            (("trials", 0, "gradient_graph"), True),
            (("trials", 1, "gradient_graph"), True),
            (("trials", 1, "packed_schedule"), False),
            (("trials", 0, "first_call_ns"), {"rust": 4}),
            (("trials", 1, "first_call_ns", "jax"), True),
            (("trials", 1, "first_call_ns", "rust"), 0),
            (("trials", 0, "build", "cube_adam"), False),
            (("trials", 0, "build", "row_losses"), False),
            *((("trials", 1, "rolling_width"), w) for w in (None, 4, 8.0)),
        ):
            corrupt = deepcopy(report)
            item = corrupt
            for key in path[:-1]:
                item = item[key]
            item[path[-1]] = value
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                _audit.validate(corrupt, status)
        for width in (True, 0, 1.0, 3, 64):
            for item in (report, report["execution"], *report["trials"]):
                item["rolling_width"] = width
            with self.assertRaisesRegex(ValueError, "invalid rolling width"):
                _audit.validate(report, status)

    def test_wire_spec_and_retained_worker_failure(self):
        for group in (False, True):
            args = SimpleNamespace(
                shape="tiny",
                objective="ce",
                seed=41,
                powi=False,
                group=group,
                gradient=False,
                rolling=None,
                cuda=False,
                pairs=1,
            )
            with (
                patch.dict(panel.os.environ),
                patch.object(panel.cfg, "configure", return_value={}),
                patch.object(
                    panel, "one", side_effect=RuntimeError("stopped")
                ) as worker,
            ):
                report, status = panel.execute(args)
            expected = replay()["spec"]
            if group:
                expected["group"] = True
            self.assertEqual(worker.call_args.args[1], expected)
            self.assertEqual(report["timed_loss_reads"], 1 if group else 32)
            self.assertEqual(report["error"]["detail"], "stopped")
            self.assertEqual(status, 2)
            self.assertNotIn("summary", report)

    def test_shared_objective_error_keeps_the_observed_loss(self):
        data = replay("mse")
        _, arrays = panel.fixture(data)
        record = {
            "params": arrays[0],
            "scores": np.zeros_like(arrays[-1]),
            "traces": [[49.0]],
        }
        records = dict.fromkeys(panel.WORKERS, record)
        observed = panel.verify(records, arrays[0], arrays[-1], "mse", 1, 1, 49 / 3)
        self.assertFalse(observed["close"])
        self.assertEqual(observed["gap"]["losses"]["max_abs"], 0.0)
        for key in panel.WORKERS:
            mismatch = observed[key]["first_loss_mismatch"]
            self.assertEqual(mismatch["actual"], 49.0)
            self.assertEqual(mismatch["reference"], 49 / 3)

    def test_preserve_all_pairs_and_suppress_unmatched_ratios(self):
        data = replay()
        spec = data["spec"]
        digest, arrays = panel.fixture(data)
        loss = panel.initial_loss(spec, arrays)
        counters = MEMORY | {"gpu_resident_mib": None}

        def run(bad, powi=False):
            def request(worker, command):
                steps, count, inspect = command
                losses = np.full((count, steps), loss)
                if inspect and worker == "rust" and steps == bad:
                    losses[0, 12] += 1
                return {
                    "params": arrays[0],
                    "scores": np.zeros_like(arrays[-1]),
                    "times_ns": [100] * count,
                    "traces": losses,
                }

            trial = {
                "fixture": digest,
                "backend": "cpu",
                "checks": {},
                "reference_loss": loss,
                "order": list(panel.WORKERS),
            }
            with (
                patch.object(panel.cfg, "call", request),
                patch.object(
                    panel,
                    "memory",
                    side_effect=[counters, counters | {"peak_mib": None}],
                ),
            ):
                panel.measure(
                    {k: k for k in panel.WORKERS},
                    trial,
                    SimpleNamespace(cuda=False, powi=powi, repeat=2),
                    spec,
                    arrays,
                    None,
                )
            return trial

        for bad, audit in [(None, False), (33, False), (129, False), (None, True)]:
            with self.subTest(bad=bad, audit=audit):
                first, last = run(None, audit), run(bad, audit)
                result = {"spec": spec, "trials": [first, last], "powi": audit}
                panel.summarize_panel(result)
                json.dumps(result, allow_nan=False)
                self.assertEqual(result["matched"], bad != 33)
                self.assertEqual(result["trajectory_match"], bad != 129)
                self.assertEqual("times_ns" in last, not audit)
                self.assertEqual("paired" in result, not bad and not audit)
                self.assertEqual("summary" in result, not bad and not audit)
                if bad:
                    gap = last["checks"][str(bad)]["gap"]["losses"]
                    self.assertEqual(gap["first"]["step"], 13)
                    self.assertEqual(gap["first"]["repeat"], 0)
                    self.assertAlmostEqual(gap["first"]["actual"], loss + 1, places=6)
                    self.assertAlmostEqual(gap["first"]["reference"], loss, places=6)
                peak, rss, *_ = result["memory"]
                self.assertEqual(peak["status"], "incomplete")
                self.assertIsNone(peak["peer_max_mib"])
                self.assertEqual(rss["paired_ratio"], None if bad or audit else 1)


if __name__ == "__main__":
    unittest.main()
