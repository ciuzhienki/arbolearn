"""Exercise the isolated affinity diagnostic without changing a CPU mask."""

import argparse
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cubecl"))

import conditions
import placement

control = placement.control


class Placement(unittest.TestCase):
    def setUp(self):
        self.worker = argparse.Namespace(pid=101)
        self.threads = {
            "101": argparse.Namespace(name="q_control"),
            "102": argparse.Namespace(name="other-DSD-"),
            "103": argparse.Namespace(name="DSD-0"),
        }
        self.masks = {tid: {4, 13} for tid in [0, 101, 102, 103, 104, 105]}

        def assign(tid, mask):
            self.masks[tid] = set(mask)

        self.system = Mock()
        self.system.sched_getaffinity.side_effect = self.masks.__getitem__
        self.system.sched_setaffinity.side_effect = assign
        self.enterContext(patch.object(placement, "os", self.system))
        self.enterContext(
            patch.object(control, "scheduling", return_value=self.threads)
        )

    def test_split_places_all_services_on_the_other_allowed_cpu(self):
        for n in range(1, 4):
            self.threads[str(102 + n)] = argparse.Namespace(name=f"DSD-{n}")
            for client in (0, 1):
                with self.subTest(services=n, client=client):
                    for tid in self.masks:
                        self.masks[tid] = {4, 13}
                    row = placement.place(
                        self.worker, "rust", client=client, pair="default"
                    )
                    cpus = [4, 13]
                    self.assertEqual(
                        row["affinity"]["rust"],
                        [[cpus[client]]] + [[cpus[1 - client]]] * n,
                    )
                    self.assertEqual(self.masks[0], {4, 13})
                    self.assertEqual(self.masks[102], {4, 13})

    def test_default_is_observed_and_together_uses_the_client_cpu(self):
        default = placement.place(self.worker, "reference", client=1, pair="default")
        self.system.sched_setaffinity.assert_not_called()
        self.assertEqual(default["affinity"], {"reference": [[4, 13], [4, 13]]})
        shared = placement.place(self.worker, "reference", client=1, pair="together")
        self.assertEqual(shared["affinity"], {"reference": [[13], [13]]})
        self.assertEqual(shared["placement"]["reference"]["mode"], "together")
        self.assertEqual(self.masks[102], {4, 13})

    def test_checks_every_initial_mask_before_writing_and_reads_back(self):
        for tid in (0, 101, 103):
            self.masks[tid] = {13}
            with self.assertRaisesRegex(RuntimeError, "two"):
                placement.place(self.worker, "rust", client=0, pair="together")
            self.masks[tid] = {4, 13}
        self.system.sched_setaffinity.assert_not_called()
        self.system.sched_setaffinity.side_effect = None
        with self.assertRaisesRegex(RuntimeError, "affinity mismatch"):
            placement.place(self.worker, "rust", client=0, pair="together")

    def test_missing_device_service_does_not_silently_measure_another_policy(self):
        del self.threads["103"]
        with self.assertRaisesRegex(RuntimeError, "DSD"):
            placement.place(self.worker, "rust", client=1, pair="default")
        self.system.sched_setaffinity.assert_not_called()


class Driver(unittest.TestCase):
    command = ("bin", "--pair", "default", "--client", "0")

    def test_same_binary_and_order_seed_without_changing_the_control_cli(self):
        with patch.object(control, "execute", return_value=2) as execute:
            code = placement.main(
                [*self.command, "--engine", "graph", "--repeat", "31"]
            )
        self.assertEqual(code, 2)
        (args,) = execute.call_args.args
        self.assertTrue(args.cuda and args.isolate_workers and args.diagnostics)
        self.assertEqual(args.program, args.reference)
        self.assertEqual((args.engine, args.inference), ("graph", "graph"))
        self.assertEqual((args.workers, args.order_seed, args.repeat), (2, 76210, 31))
        self.assertTrue(callable(execute.call_args.kwargs["prepare_worker"]))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            control.options(self.command)

    def test_grouped_placements_hold_engine_and_synchronization_fixed(self):
        for engine in ("gradient", "rolling"):
            args, _ = placement.options(
                [
                    *self.command,
                    "--engine",
                    engine,
                    "--steps",
                    "12",
                    "--group-steps",
                    "3",
                ]
            )
            self.assertEqual(args.engine, engine)
            self.assertEqual(args.group_steps, 3)
            self.assertEqual(args.boundary, "fit")
            self.assertIsNone(args.reference_engine)
            self.assertEqual(args.reference, args.program)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            placement.options([*self.command, "--engine", "rolling"])

    def test_rejects_gates_and_incompatible_controls(self):
        for flags in [
            "--gate",
            "--policy-gate --seed 1 2 3 4 5 6 7 8",
            "--reference other",
            "--reference-engine graph",
            "--inference resident",
            "--reference-inference resident",
            "--workers 1",
            "--no-isolate-workers",
            "--client 2",
            "--engine schedule",
        ]:
            with (
                self.subTest(flags=flags),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                placement.options([*self.command, *flags.split()])

    def test_prepare_follows_setup_and_precedes_warmup_on_both_sides(self):
        args, _ = placement.options(self.command)
        events = []

        def header(worker, name, *_):
            events.append(("header", name))
            return {"problem": {}}

        def prepare(worker, name):
            events.append(("prepare", name))
            return {"affinity": {name: [[4], [13]]}}

        def observe(workers, *_):
            (name,) = workers
            events.append(("observe", name))
            return {
                op: {"diagnostics": {"conditions": {name: [{}]}}}
                for op in ("train", "infer")
            }

        args.prepare_worker = prepare
        with (
            patch.object(
                control,
                "command",
                side_effect=lambda name, *_: contextlib.nullcontext(name),
            ),
            patch.object(control, "header", header),
            patch.object(control, "observe", observe),
            patch.object(control, "validate_reference"),
            patch.object(control, "pair_result", side_effect=lambda *args: args[-1]),
            patch.object(control, "score"),
        ):
            pairs = control.isolated_pairs({}, args, "reference", [False, True])
        order = ["rust", "reference", "reference", "rust"]
        self.assertEqual(
            events,
            [
                (step, name)
                for name in order
                for step in ("header", "prepare", "observe")
            ]
            + [("header", "rust")],
        )
        for sample in pairs:
            for op in ("train", "infer"):
                diag = sample[op]["diagnostics"]
                self.assertEqual(set(diag["conditions"]), {"rust", "reference"})
                self.assertEqual(
                    diag["affinity"], {"rust": [[4], [13]], "reference": [[4], [13]]}
                )


class PairedConditions(unittest.TestCase):
    def fixture(self):
        self.profiles = [
            {"conditions": {"rust": [{"sm_mhz_before": 900}], "jax": [{}]}},
            {"conditions": {"rust": [{}], "jax": [{"sm_mhz_after": 765}]}},
        ]
        case = {
            "clocks": {"relative_spread": [None, 0.05], "limit": 0.05},
            "diagnostics": self.profiles,
            "scheduler": {"rust": {"share": [0.2, 0.4]}, "jax": {"share": [0.1, None]}},
            "paired": {"median": {"ratios": [0.5, 2.0]}, "p95": {"ratios": [0.5, 2.0]}},
            "rust": {"blocks_ns": [[800], [1200]]},
            "jax": {"blocks_ns": [[1600], [600]]},
        }
        return {
            "peer": "jax",
            "pair_unit": "process",
            "results": {"case": {"train": case}},
        }

    def test_wait_and_clock_gaps_remain_on_the_original_pair(self):
        report = self.fixture()
        rows = list(conditions.pairs(report, "train"))
        self.assertEqual([r["matched"] for r in rows], [None, True])
        self.assertEqual([r["rust_mhz_before"] for r in rows], [900, None])
        self.assertEqual([r["peer_mhz_after"] for r in rows], [None, 765])
        self.assertEqual([r["peer_wait_share"] for r in rows], [0.1, None])
        self.assertEqual([r["rust_us"] for r in rows], [0.8, 1.2])
        case = report["results"]["case"]["train"]
        case["diagnostics"] = {
            "conditions": {
                name: [p["conditions"][name][0] for p in self.profiles]
                for name in ("rust", "jax")
            }
        }
        self.assertEqual(list(conditions.pairs(report, "train")), rows)

    def test_ratios_cannot_move_between_requests(self):
        for metric in ("median", "p95"):
            data = self.fixture()
            data["results"]["case"]["train"]["paired"][metric]["ratios"].reverse()
            with (
                self.subTest(metric=metric),
                self.assertRaisesRegex(ValueError, f"inconsistent {metric} ratios"),
            ):
                list(conditions.pairs(data, "train"))

    def test_matching_invalid_clocks_do_not_make_durations_valid(self):
        for value in (True, 0, -1, 1.5):
            data = self.fixture()
            data["results"]["case"]["train"]["rust"]["blocks_ns"][0][0] = value
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "invalid timings"),
            ):
                list(conditions.pairs(data, "train"))

    def test_each_process_must_contribute_both_sides(self):
        report = self.fixture()
        a, b = (p["conditions"]["jax"] for p in self.profiles)
        b.append(a.pop())
        with self.assertRaises(ValueError):
            list(conditions.pairs(report, "train"))

    def test_request_cpu_use_is_distinct_from_wall_time_and_runnable_demand(self):
        report = self.fixture()
        case = report["results"]["case"]["train"]
        for side in ("rust", "jax"):
            case[side]["blocks_ns"][0] *= 2

        def sample(name, cpu, wait):
            return {"thread": name, "cpu_ms": cpu, "runnable_ms": wait}

        self.profiles[0]["blocks"] = {
            "rust": [[sample("DSD-0-0", 3, 2), sample("caller", 5, 0)]],
            "jax": [[sample("caller", 9, 1)]],
        }
        self.profiles[1]["blocks"] = {
            "rust": [[sample("caller", 3, 2)]],
            "jax": [[]],
        }
        a, b = conditions.pairs(report, "train", include_threads=True)
        self.assertEqual(a["rust_cpu_us"], 4000.0)
        self.assertEqual(a["rust_service_cpu_us"], 1500.0)
        self.assertEqual(a["rust_runnable_us"], 1000.0)
        self.assertEqual(a["peer_cpu_us"], 4500.0)
        self.assertIsNone(a["peer_service_cpu_us"])
        self.assertEqual(b["rust_cpu_us"], 3000.0)
        self.assertIsNone(b["peer_cpu_us"])
        self.assertIsNone(b["peer_runnable_us"])
        self.assertNotIn("rust_cpu_us", next(conditions.pairs(report, "train")))
        case["scheduler"]["rust"]["share"][0] = 0.0
        with self.assertRaisesRegex(ValueError, "runnable share"):
            list(conditions.pairs(report, "train", include_threads=True))

    def test_costs_cannot_impute_an_unobserved_cpu(self):
        with self.assertRaisesRegex(TypeError, "missing"):
            list(conditions.pairs(self.fixture(), "train", include_threads=True))
        for value in (True, -1.0, float("nan")):
            bad = {"thread": "caller", "cpu_ms": value, "runnable_ms": 0.0}
            with self.assertRaisesRegex(ValueError, "cpu_ms"):
                conditions.thread_costs("rust", [bad], 1, 0.0)
