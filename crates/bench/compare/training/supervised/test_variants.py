"""The same paired protocol can compare different Rust builds."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import numpy as np
import panel
import variants
from test_panel import _audit, recording, replay, simulate


class Variants(unittest.TestCase):
    def run_cli(self, *flags):
        def trial(args, execution, spec, order, widths):
            return {"order": order, "matched": True, "trajectory_match": True}

        with (
            patch.object(panel.cfg, "configure", return_value={}),
            patch.object(panel.cfg, "check_programs"),
            patch.object(panel, "accelerator", return_value=None),
            patch.object(variants, "one", trial),
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(variants.main(["candidate", "reference", *flags]), 0)
        return json.loads(output.getvalue())

    def test_plans_preserve_fixtures_and_identify_the_executing_worker(self):
        data = replay("joint", "odd")
        spec = data["spec"]
        expected = panel.rust_header(data, spec, "cpu")[0]
        build = data["build"]
        build.update(cpu_plan=True, mlp_plan=True, cpu_fast=True)
        checked = panel.rust_header(data, spec, "cpu", cpu_plan=True)
        self.assertEqual(checked[0], expected)
        with self.assertRaisesRegex(ValueError, "CPU plan mode differs"):
            panel.rust_header(data, spec, "cpu")
        for name in ("mlp_plan", "cpu_fast", "cpu_plan"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                panel.rust_header(
                    data | {"build": build | {name: False}}, spec, "cpu", cpu_plan=True
                )
        for flags, selection in (
            (["--cpu-plan"], (True, False)),
            (["--reference-cpu-plan"], (False, True)),
            (["--cpu-plan", "--reference-cpu-plan"], (True, True)),
        ):
            self.assertEqual(
                self.run_cli(*flags)["execution"]["cpu_plan"],
                dict(zip(variants.KEYS, selection, strict=True)),
            )
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                variants.main(["candidate", "reference", "--cuda", *flags])

    def test_step_preserves_pair_order_and_fixture_identity(self):
        grouped = self.run_cli()
        steps = self.run_cli("--step")
        self.assertEqual(steps["rolling"], dict.fromkeys(variants.KEYS))
        for group, step in zip(grouped["trials"], steps["trials"], strict=True):
            self.assertNotIn("group", step["spec"])
            self.assertEqual(group, step | {"spec": step["spec"] | {"group": True}})
            data = replay(*step["case"].split("-"))
            data["spec"] = step["spec"]
            token, _ = panel.rust_header(data, step["spec"], "cpu")
            data.update(spec=group["spec"], packed_schedule=True)
            self.assertEqual(panel.rust_header(data, group["spec"], "cpu")[0], token)
            with self.assertRaisesRegex(ValueError, "resident training sequence"):
                panel.rust_header(data | {"spec": step["spec"]}, step["spec"], "cpu")

    def test_joint_comparison_uses_all_shapes_in_both_modes(self):
        for flags in ((), ("--step",)):
            trials = self.run_cli("--joint", "--pairs", "2", *flags)["trials"]
            self.assertEqual(len(trials), 6)
            for size, shape in panel.SHAPES.items():
                rows = [r for r in trials if r["spec"]["shape"] == shape]
                self.assertEqual([r["case"] for r in rows], [f"joint-{size}"] * 2)
                self.assertTrue(all(r["spec"]["objective"] == "joint" for r in rows))
                self.assertEqual(rows[0]["order"][::-1], rows[1]["order"])
                self.assertTrue(
                    all(("group" in r["spec"]) == (not flags) for r in rows)
                )

    def test_cuda_step_and_grouped_widths(self):
        steps = self.run_cli("--cuda", "--step")
        self.assertTrue(all("group" not in row["spec"] for row in steps["trials"]))
        grouped = self.run_cli("--cuda", "--rolling", "8")
        self.assertEqual(grouped["rolling"], dict.fromkeys(variants.KEYS, 8))
        mixed = self.run_cli("--cuda", "--rolling", "32", "--reference-rolling", "8")
        self.assertEqual(mixed["rolling"], {"rust": 32, "reference": 8})

    def test_columns_are_executed_and_audited_on_the_requested_side(self):
        for side, flag in (("rust", "--columns"), ("reference", "--reference-columns")):
            report = self.run_cli("--cuda", "--rolling", "8", flag)
            self.assertEqual(
                report["execution"]["packed_columns"],
                {k: k == side for k in variants.KEYS},
            )
        report, status, programs = simulate(columns=True)
        self.assertEqual(status, 0)
        self.assertEqual(
            [cmd[1:] for cmd in programs], [["--rolling-columns", "8"]] * 2
        )
        _audit.validate(report, status)
        report["trials"][0]["build"]["packed_columns"] = False
        with self.assertRaisesRegex(ValueError, "mixed replay columns"):
            _audit.validate(report, status)

    def test_the_packed_layout_requires_multiple_recorded_groups(self):
        for width in (None, 1, 32):
            with self.assertRaisesRegex(ValueError, "multiple groups"):
                panel.check_rolling(width, False, True, True, columns=True)
        for width in (2, 4, 8, 16):
            data = recording(width)
            spec = data["spec"]
            with self.assertRaisesRegex(ValueError, "column layout differs"):
                panel.rust_header(data, spec, "gpu", rolling=width, columns=True)
            data["build"]["packed_columns"] = True
            panel.rust_header(data, spec, "gpu", rolling=width, columns=True)
            with self.assertRaisesRegex(ValueError, "column layout differs"):
                panel.rust_header(data, spec, "gpu", rolling=width)

    def test_invalid_widths_fail_before_starting_workers(self):
        for option in ("--rolling", "--reference-rolling"):
            for flags in (
                (option, "8"),
                ("--cuda", "--step", option, "8"),
                ("--cuda", "--joint", option, "8"),
                ("--cuda", option, "3"),
            ):
                with (
                    self.subTest(flags=flags),
                    patch.object(
                        panel.cfg,
                        "configure",
                        side_effect=AssertionError("unexpected setup"),
                    ),
                ):
                    with (
                        redirect_stderr(io.StringIO()),
                        self.assertRaises(SystemExit) as error,
                    ):
                        variants.main(["candidate", "reference", *flags])
                    self.assertEqual(error.exception.code, 2)

    def test_order_balances_each_case_and_counts_every_seed_once(self):
        rows = list(variants.schedule(12, 461))
        self.assertEqual(rows, list(variants.schedule(12, 461)))
        self.assertEqual(len(rows), 36)
        for objective, size in variants.CASES:
            trials = [
                (spec, order)
                for name, spec, order in rows
                if name == f"{objective}-{size}"
            ]
            self.assertEqual([s["seed"] for s, _ in trials], list(range(461, 473)))
            self.assertEqual(sum(o[0] == "rust" for _, o in trials), 6)
            for spec, order in trials:
                self.assertTrue(spec["group"])
                self.assertEqual(spec["shape"], panel.SHAPES[size])
                self.assertEqual(spec["objective"], objective)
                self.assertCountEqual(order, variants.KEYS)

    def test_candidate_witness_stays_oriented_when_reference_runs_first(self):
        data = replay()
        _, arrays = panel.fixture(data)
        loss = panel.initial_loss(data["spec"], arrays)

        def report(x):
            return {
                "params": arrays[0],
                "traces": [[loss, x]],
                "scores": np.zeros_like(arrays[-1]),
            }

        def check(pair):
            return panel.verify(
                pair, arrays[0], arrays[-1], "ce", 2, 1, loss, keys=variants.KEYS
            )

        result = check({"reference": report(1), "rust": report(2)})
        self.assertFalse(result["close"])
        witness = result["gap"]["losses"]["first"]
        self.assertEqual(witness["step"], 2)
        self.assertEqual(witness["actual"], 2)
        self.assertEqual(witness["reference"], 1)
        with self.assertRaisesRegex(ValueError, "wrong worker pair"):
            check({"jax": report(1), "rust": report(2)})


if __name__ == "__main__":
    unittest.main()
