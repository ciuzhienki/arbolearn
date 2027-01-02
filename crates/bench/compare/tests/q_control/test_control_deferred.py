"""Rolling fits may defer loss reads while preserving each group submission."""

import contextlib
import io
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import control_config as config
import control_gaps
import control_options
import control_profile
import control_profile_checks as checks
import control_table

if __package__:
    from .test_control_table import report as training_report
else:
    from test_control_table import report as training_report

SPEC = {
    "engine": "rolling",
    "boundary": "fit",
    "inference": "resident",
    "steps": 6,
    "group_steps": 2,
    "sync": 4,
    "method": "double",
    "batch": 1,
    "seed": 41,
}
DEFERRED = SPEC | {"defer_losses": True}


def header(spec):
    return {
        "backend": "gpu",
        "model_transfer": False,
        "weights": [1.0],
        "host_head": [1, 2],
        "problem": {
            "spec": spec,
            "samples": [{"discount": int(i == 4)} for i in range(6)],
            "live": [0],
            "features": [[0]],
            "legal": [[0, 1]],
        },
    }


@patch.dict(os.environ, JAX_DISABLE_JIT="0")
class DeferredContract(unittest.TestCase):
    def test_timing_and_profiling_request_the_same_rolling_fits(self):
        for options, prefix in (
            (control_options.options, ["binary", "--cuda"]),
            (
                control_profile.options,
                ["--program", "binary", "--output", "out", "--jax"],
            ),
        ):
            base = [*prefix, "--steps", "6", "--engine", "rolling"]
            for width in (1, 2, 6):
                args = [*base, "--group-steps", str(width)]
                old = config.settings(options(args), "lake", "double", 41)
                self.assertNotIn("defer_losses", old)
                parsed = options([*args, "--defer-losses"])
                spec = config.settings(parsed, "lake", "double", 41)
                self.assertEqual(spec, old | {"defer_losses": True})
                self.assertEqual(config.boundary_label(old), f"group({width})")
                self.assertEqual(
                    config.boundary_label(spec), f"group({width}) deferred"
                )
                config.check_cpu_dispatch(parsed, {"defer_losses": True})
                for reply in ({}, {"defer_losses": False}, {"defer_losses": 1}):
                    with self.assertRaisesRegex(ValueError, "loss synchronization"):
                        config.check_cpu_dispatch(parsed, reply)
                with self.assertRaisesRegex(ValueError, "loss synchronization"):
                    config.check_cpu_dispatch(options(args), {"defer_losses": True})

    def test_reject_incompatible_settings_before_launch(self):
        for options, prefix, invalid in (
            (
                control_options.options,
                "binary --cuda",
                "--reference ref --reference-engine burn",
            ),
            (
                control_profile.options,
                "--program binary --output out --jax",
                "--cpu --compilations",
            ),
        ):
            for flags in (
                "--engine rolling",
                "--engine burn --group-steps 2",
                "--engine rolling --group-steps 4",
                "--engine rolling --group-steps 2 --boundary step",
                "--engine rolling --group-steps 2 --jax-static",
                "--engine rolling --group-steps 2 " + invalid,
            ):
                with (
                    self.subTest(prefix=prefix, flags=flags),
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    options(
                        [
                            *prefix.split(),
                            "--defer-losses",
                            "--steps",
                            "6",
                            *flags.split(),
                        ]
                    )
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            control_profile.options(["--sqlite", "existing", "--defer-losses"])

    def test_replay_digest_identifies_synchronization_and_workload_does_not(self):
        grouped = config.replay_metadata(header(SPEC), SPEC)
        deferred = config.replay_metadata(header(DEFERRED), DEFERRED)
        self.assertNotEqual(grouped["replay_sha256"], deferred["replay_sha256"])
        self.assertEqual(grouped["workload_sha256"], deferred["workload_sha256"])
        report = {
            "workers": 2,
            "affinity": [0, 1],
            "build": {},
            "machine": "x86_64",
            "program_sha256": "0" * 64,
            "backend": "rust",
            "operation": "train",
            "warmup": 2,
            "repeat": 3,
            "scope": "warm",
        }
        key = control_gaps.identity
        self.assertEqual(key(report | grouped, False), key(report | deferred, False))
        # Even when a stale replay digest is retained, an executable swap
        # cannot change the submission boundary.
        changed = report | grouped | {"spec": DEFERRED}
        self.assertNotEqual(key(report | grouped, True), key(changed, True))
        for actual, expected in ((SPEC, DEFERRED), (DEFERRED, SPEC)):
            with self.assertRaisesRegex(ValueError, "requested replay"):
                config.check_spec(header(actual), expected)
            with self.assertRaisesRegex(ValueError, "execution contract"):
                config.validate_reference(
                    header(actual), header(expected), "rolling", "resident"
                )

    def test_invalid_spec_or_nonresident_metadata_is_rejected(self):
        for change in (
            {"defer_losses": 1},
            {"defer_losses": None},
            {"engine": "burn"},
            {"boundary": "step"},
            {"steps": 0},
            {"group_steps": None},
            {"group_steps": True},
            {"group_steps": 4},
        ):
            spec = DEFERRED | change
            with self.subTest(change=change), self.assertRaises(ValueError):
                config.replay_metadata(header(spec), spec)
        for change in (
            {"backend": "cpu"},
            {"model_transfer": True},
            {"jax_static": True},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                config.check_spec(header(DEFERRED) | change, DEFERRED)

    def test_profile_allows_multiple_copies_per_fence_and_requires_all_bytes(self):
        def payload(spec, calls, size, upload=0, operation="train"):
            transfers = {
                "dtoh": {"calls": calls, "bytes": size},
                "htod": {"calls": 2, "bytes": upload},
            }
            return checks.payload({"transfers": transfers}, header(spec), operation, 2)

        ordinary = payload(SPEC, 6, 48)
        self.assertEqual(payload(DEFERRED, 2, 48), ordinary)
        self.assertEqual(payload(DEFERRED, 6, 48), ordinary)
        for args in (
            (SPEC, 2, 48),
            (DEFERRED, 1, 48),
            (DEFERRED, 6, 47),
            (DEFERRED, 6, 48, 4),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                payload(*args)
        for mode, size in (("resident", 0), ("graph", 0), ("upload", 8)):
            for spec in (SPEC, DEFERRED):
                data = spec | {"inference": mode}
                measured = payload(data, 2, 16, size, "infer")
                self.assertEqual(measured["required_bytes"], {"htod": size, "dtoh": 16})
                with self.assertRaises(ValueError):
                    payload(data, 2, 16, 8 - size, "infer")

    def test_archive_requires_a_resident_fit_and_labels_only_training(self):
        report = training_report()
        trial = next(iter(report["results"].values()))
        trial.update(backend="gpu", jax_cpu_async=None)
        trial["spec"].update(
            engine="rolling", boundary="fit", group_steps=1, defer_losses=True
        )
        control_table.check_measurements(report)
        for op, expected in (("train", "group(1) deferred"), ("infer", None)):
            row = control_table.observation(report, trial, op, "phase", "trial", "gpu")
            self.assertEqual(row["boundary"], expected)
        for change in (
            {"backend": "cpu"},
            {"model_transfer": True},
            {"reference_engine": "burn"},
            {"jax_static": True},
            {"spec": trial["spec"] | {"defer_losses": 1}},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                control_table.check_measurements(
                    report | {"results": {"trial": trial | change}}
                )

    def test_refresh_saves_only_the_previous_loss_and_preserves_input_layout(self):
        for method, ordinary in (("double", 9), ("returns", 7)):
            current = header(SPEC | {"method": method})
            deferred = header(DEFERRED | {"method": method})
            self.assertEqual(checks.rolling_groups(current["problem"]), (3, ordinary))
            self.assertEqual(checks.rolling_groups(deferred["problem"]), (3, 9))
            single = header(DEFERRED | {"group_steps": 6, "method": method})
            self.assertEqual(checks.rolling_groups(single["problem"]), (1, 3))
            trace = {"graphs": {"calls": 6}, "external": {"calls": 18}}
            checks.check_graphs(trace, deferred, 2, "train")
            if ordinary != 9:
                with self.assertRaisesRegex(ValueError, "refresh"):
                    checks.check_graphs(trace, current, 2, "train")
            for compact in (False, True):
                self.assertEqual(
                    checks.jax_successor_rows(current | {"jax_compact": compact}),
                    checks.jax_successor_rows(deferred | {"jax_compact": compact}),
                )


class DeferredJax(unittest.TestCase):
    def test_all_scans_precede_host_access_even_when_first_loss_is_invalid(self):
        try:
            import control_jax as oracle
            import numpy as np
        except ModuleNotFoundError as exc:
            if exc.name != "jax":
                raise
            self.skipTest("optional JAX benchmark is not installed")

        class DeviceLoss:
            def __array__(self, *_args, **_kwargs):
                raise AssertionError("unexpected individual loss read")

        groups = tuple(range(3))
        states = [object() for _ in range(4)]
        outputs = [DeviceLoss() for _ in groups]

        def submit(state, group):
            self.assertIs(state, states[group])
            events.append(group)
            return states[group + 1], outputs[group]

        def jit(_function, *, donate_argnums=()):
            donations.append(donate_argnums)
            if len(donations) == 1:
                return lambda _weights: states[0]
            return submit

        def fetch(values):
            self.assertEqual(values, outputs)
            events.append("read")
            return [host[2 * i : 2 * i + 2] for i in groups]

        def ready(state):
            self.assertIs(state, states[-1])
            events.append("wait")
            return state

        device = SimpleNamespace(jit=jit, device_get=fetch, block_until_ready=ready)
        with (
            patch.object(oracle, "jax", device),
            patch.object(oracle, "updates", return_value=(object(), object())),
        ):
            for finite in (True, False):
                donations, events = [], []
                host = np.arange(6, dtype=np.float32)
                train = oracle.trainer(DEFERRED)
                fit = oracle.fit_function(train, object(), groups, None)
                if finite:
                    state, losses = fit()
                    self.assertIs(state, states[-1])
                    np.testing.assert_array_equal(losses, host)
                else:
                    host[0] = np.nan
                    with self.assertRaisesRegex(ValueError, "non-finite training loss"):
                        fit()
                self.assertEqual(donations, [(), (0,)])
                self.assertEqual(events, [0, 1, 2, "read", "wait"])
