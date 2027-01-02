"""Check the student driver, worker protocol and statistics without a GPU."""

import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "python" / "othello_fit")]

import compare_student as driver
import worker
from test_gradient_clocks import EPOCH, reading
from test_student_check import fit

WINDOW = {"start_unix_ns": EPOCH + 100, "end_unix_ns": EPOCH + 200}
ARCHIVE = b'{"holdout":1}'
DIGEST = hashlib.sha256(ARCHIVE).hexdigest()


def trace(mhz=1000):
    # Include two partial reads and outliers outside the brackets.
    return [
        reading(i, mhz if 90 <= i <= 210 else 50)
        for i in (20, 90, 98, 110, 160, 198, 210, 240)
    ]


def raw(name, **changes):
    row = fit(driver.NAMES[name])
    del row["record_sha256"]
    return json.dumps(row | WINDOW | changes).encode()


def quality():
    return {
        "holdout": 4,
        "arms": {
            name: {"optimal": 3, "mean_regret": 0.5, "value_mae": 0.1}
            for name in driver.NAMES
        },
        "pairs": [{"disagreements": 0, "equal_score_disagreements": 0}],
    }


def pair(rust=(2000, 2000, 4000), jax=(1000, 1000, 4000), spread=0.05):
    arms = {}
    for name, times in (("rust", rust), ("jax", jax)):
        row = fit(driver.NAMES[name])
        del row["first"], row["final"]
        row.update(
            first_fit_ns=100_000_000,
            process_ns=500_000_000,
            repeats=len(times),
            times_ns=list(times),
            end_unix_ns=100 + sum(times),
        )
        arms[name] = row
    return {"order": list(arms), "arms": arms, "clock_spread": spread}


class StudentClocks(unittest.TestCase):
    def test_brackets_survive_trimming_and_count_towards_the_spread(self):
        points = trace()
        points[1]["sm_mhz"] = 1050
        window = driver.clock_window(points, WINDOW)
        self.assertTrue(window["covered"])
        self.assertEqual(window["inside"], 2)
        self.assertEqual(window["sm_mhz_max"], 1000)
        self.assertEqual(window["samples"], points[1:-1])
        self.assertEqual((window["before_index"], window["after_index"]), (0, 5))
        arms = {
            "rust": {"clocks": window},
            "jax": {"clocks": driver.clock_window(trace(), WINDOW)},
        }
        self.assertEqual(driver.paired_clock(arms), 0.05)
        arms["jax"]["clocks"] = driver.clock_window(trace(900), WINDOW)
        self.assertEqual(driver.paired_clock(arms), 150 / 900)

    def test_missing_samples_or_discontinuous_clocks_cannot_pass(self):
        points = trace()
        missing = trace()
        missing[2]["sm_mhz"] = None
        shifted = trace()
        shifted[4]["start_unix_ns"] += 3
        for samples, issue in [
            ([], "no_samples"),
            (points[2:], "missing_bracket"),
            (points[:-2], "missing_bracket"),
            (points[:4] + points[5:], "too_few_inside"),
            (missing, "missing_mhz"),
            (shifted, "clock_discontinuity"),
        ]:
            with self.subTest(issue=issue):
                bad = driver.clock_window(samples, WINDOW)
                self.assertIn(issue, bad["issues"])
                self.assertFalse(bad["covered"])
                self.assertIsNone(
                    driver.paired_clock(
                        {
                            "rust": {"clocks": driver.clock_window(points, WINDOW)},
                            "jax": {"clocks": bad},
                        }
                    )
                )
        with patch.object(driver, "INTERVAL_NS", 20):
            self.assertIn("long_gap", driver.clock_window(points, WINDOW)["issues"])


class StudentSummary(unittest.TestCase):
    def test_pooled_fit_latency_and_update_rate_use_only_warm_calls(self):
        blocks = [
            pair((900, 1100, 1500), (200, 250, 500)),
            pair((150, 200, 250), (120, 200, 220), None),
        ]
        report = driver.summary(blocks)
        self.assertFalse(report["clock_matched"])
        self.assertEqual(report["rust"]["median_us"], 0.575)
        self.assertEqual(report["rust"]["p95_us"], 1.5)
        self.assertEqual(report["rust"]["per_second"], 4e9 / 575)
        self.assertEqual(report["paired"]["median"]["ratios"], [4.4, 1])
        self.assertEqual(report["paired"]["median"]["median_ratio"], 2.7)
        self.assertEqual(report["paired"]["p95"]["ratios"], [3, 250 / 220])
        self.assertEqual(len(report["rust"]["blocks_ns"]), 2)
        self.assertFalse(driver.summary([pair(spread=0.0501)])["clock_matched"])

    def test_holm_counts_both_metrics_and_ties_stay_in_the_denominator(self):
        report = driver.summary([pair() for _ in range(8)])
        self.assertTrue(report["clock_matched"])
        median, tail = (report["paired"][k] for k in ("median", "p95"))
        self.assertEqual(median["family_size"], 2)
        self.assertEqual(median["p"], 1 / 256)
        self.assertEqual(median["holm_p"], 2 / 256)
        self.assertEqual(median["family_interval"], (2, 2))
        self.assertTrue(median["regression"])
        self.assertEqual(tail["holm_p"], 1)
        self.assertFalse(tail["regression"])

    def test_cannot_pool_different_archives_or_schedules(self):
        with self.assertRaises(ValueError):
            driver.summary([])
        for changes in [
            {"record_sha256": "f" * 64},
            {"steps": 8},
            {"group_steps": 4, "groups": 1},
            {"separate_values": False},
            {"repeats": 2},
            {"times_ns": [1, True, 3]},
            {"repeat_loss_max_spread": -1.0},
        ]:
            mixed = pair()
            for row in mixed["arms"].values():
                row.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                driver.summary([pair(), mixed])


class StudentDriver(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "record.json"
        self.path.write_bytes(ARCHIVE)

    def test_full_run_balances_order_and_retains_unmatched_blocks(self):
        self.assertIsNotNone(importlib.util.find_spec("burn_net"))
        self.assertIsNotNone(importlib.util.find_spec("replay_numpy"))
        output = self.path.parent / "results"
        paths = set()

        def capture(command, env):
            name = "rust" if "--student-training" in command else "jax"
            path = command[-5]
            self.assertNotEqual(path, self.path)
            self.assertEqual(path.read_bytes(), ARCHIVE)
            paths.add(path)
            self.assertEqual(env["JAX_PLATFORMS"], "cuda")
            self.assertEqual(env["XLA_PYTHON_CLIENT_PREALLOCATE"], "false")
            return raw(name), [], {"peak_mib": 7}, 1_000_000

        args = [
            sys.executable,
            str(self.path),
            str(output),
            "--group",
            "2",
            "--blocks",
            "4",
            "--warmup-ms",
            "1",
            "--repeats",
            "2",
            "--keep-weights",
        ]
        with (
            patch.dict(
                driver.os.environ,
                XLA_FLAGS="--xla_dump_to=/private/path "
                "--xla_gpu_deterministic_ops=true",
            ),
            patch.object(driver, "capture", side_effect=capture),
            patch.object(driver, "accelerator", return_value=None),
            patch.object(
                driver.quality_student, "evaluate", return_value=quality()
            ) as grade,
            redirect_stdout(io.StringIO()),
        ):
            driver.main(args)
        self.assertEqual(len(paths), 1)
        self.assertFalse(paths.pop().exists())
        self.assertEqual(grade.call_count, 4)
        self.assertEqual(list(grade.call_args.args[1]), ["rust", "jax"])

        def read(name):
            return json.loads((output / name).read_text(encoding="utf-8"))

        run = read("run.json")
        self.assertEqual(run["order"].count(["rust", "jax"]), 2)
        self.assertEqual(run["order"].count(["jax", "rust"]), 2)
        report = read("summary.json")
        self.assertFalse(report["clock_matched"])
        self.assertIs(run["deterministic_ops_requested"], True)
        self.assertEqual(report["repeatability"]["jax"]["workers"], 4)
        self.assertTrue(report["repeatability"]["rust"]["last_fit_bitwise_equal"])
        for file in output.glob("*.json"):
            self.assertNotIn(b"/private/path", file.read_bytes())
        for i, order in enumerate(run["order"]):
            result = read(f"pair-{i}.json")
            for field in ("program_sha256", "deterministic_ops_requested"):
                self.assertEqual(result[field], run[field])
                self.assertEqual(report[field], run[field])
            self.assertEqual(result["order"], order)
            self.assertEqual(result["accuracy"]["record_sha256"], DIGEST)
            for name in order:
                arm = result["arms"][name]
                self.assertNotIn("first", arm)
                self.assertNotIn("final", arm)
                self.assertEqual(arm["memory"]["peak_mib"], 7)
                self.assertEqual(arm["process_ns"], 1_000_000)
                self.assertEqual(
                    read(f"{i}-{name}.json")["final"], fit(driver.NAMES[name])["final"]
                )

    def test_invalid_identity_or_duplicate_fields_never_reach_grading(self):
        for bad in [
            raw("jax"),
            raw("rust", record_sha256=DIGEST),
            b'{"trainer":"Student",' + raw("rust")[1:],
        ]:
            with self.assertRaises(ValueError):
                driver.read_fit(bad, DIGEST, "rust")
        commands = {"rust": [self.path], "jax": ["worker"]}

        def measure(order):
            driver.measure(
                commands,
                self.path,
                DIGEST,
                order,
                {},
                program=driver.check_student.binary_id(self.path),
            )

        with patch.object(driver, "capture") as capture:
            for order in [[], ["jax"], ["rust", "rust"], ["rust", "jax", "rust"]]:
                with self.assertRaises(ValueError):
                    measure(order)
            capture.assert_not_called()
            capture.side_effect = [
                (raw("rust"), [], {}, 1),
                (raw("jax", group_steps=4, groups=1), [], {}, 1),
            ]
            with self.assertRaisesRegex(ValueError, "group_steps"):
                measure(list(commands))
            self.path.write_bytes(b"{}")
            capture.side_effect = [(raw("rust"), [], {}, 1)]
            with self.assertRaisesRegex(ValueError, "archive"):
                measure(list(commands))

    def test_recheck_binary_before_pair_and_after_either_worker(self):
        binary = self.path.with_name("student")
        commands = {"rust": [binary], "jax": ["worker"]}
        for when in (0, 1, 2):
            binary.write_bytes(b"changed" if when == 0 else ARCHIVE)

            def replace(command, env, when=when):
                name = "rust" if command == commands["rust"] else "jax"
                if when == (1 if name == "rust" else 2):
                    binary.write_bytes(b"changed")
                return raw(name), [], {}, 1

            with (
                self.subTest(when=when),
                patch.object(driver, "capture", side_effect=replace) as capture,
                self.assertRaisesRegex(ValueError, "program changed"),
            ):
                driver.measure(
                    commands, self.path, DIGEST, list(commands), {}, program=DIGEST
                )
            self.assertEqual(capture.call_count, when)


class StudentHandshake(unittest.TestCase):
    def capture(self, code):
        with (
            patch.object(driver, "sm_clock", return_value=nullcontext(lambda: 1350)),
            patch.object(driver, "process_memory", return_value={"peak_mib": 12}),
            patch.object(driver, "cuda_libs", return_value={"cuda": ["libcuda.so"]}),
            patch.object(driver, "gpu_mib", return_value=20),
        ):
            return driver.capture([sys.executable, "-BS", "-c", code], {})

    def test_subprocess_waits_for_audit_before_emitting_results(self):
        output, samples, memory, elapsed = self.capture("""
import sys
assert sys.argv[1:] == ['--observe']
print('fit-done', flush=True)
assert sys.stdin.readline().strip() == 'audit'
print('accepted')
""")
        self.assertEqual(output, b"accepted\n")
        self.assertGreaterEqual(len(samples), 2)
        self.assertEqual(memory["gpu_resident_mib"], 20)
        self.assertEqual(memory["peak_mib"], 12)
        self.assertGreater(elapsed, 0)

    def test_timeout_reaps_workers_with_partial_messages_or_stalled_audits(self):
        for code in [
            "print('fit', end='', flush=True)",
            "print('fit-done', flush=True); input()",
        ]:
            with (
                patch.object(driver, "WORKER_TIMEOUT", 0.15),
                self.assertRaises(subprocess.TimeoutExpired),
            ):
                self.capture(code + "; import time; time.sleep(30)")

    def test_eof_wrong_barrier_and_exit_after_audit_are_fatal(self):
        for code in ["raise SystemExit(3)", "print('other', flush=True); input()"]:
            with self.assertRaisesRegex(RuntimeError, "memory barrier"):
                self.capture(code)
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.capture("print('fit-done', flush=True); input(); raise SystemExit(7)")
        self.assertEqual(error.exception.returncode, 7)


class StudentWorker(unittest.TestCase):
    def test_profile_wraps_only_repeats_and_stops_on_failure(self):
        for fail in [False, True]:
            events = []
            model = Mock()
            losses = MagicMock(shape=(2,))
            losses.tolist.return_value = [0.5, 0.25]
            numpy = Mock()
            numpy.max.return_value = 0.0

            def fit_once(events=events, fail=fail, losses=losses):
                events.append("fit")
                if fail and len(events) == 4:
                    raise RuntimeError("failed fit")
                return len(events), losses

            def profiler(events=events):
                events.append("start")
                return lambda: events.append("stop"), None

            model.fit.side_effect = fit_once
            ticks = count(0, 1_000_000)
            clock = SimpleNamespace(
                perf_counter_ns=ticks.__next__, time_ns=ticks.__next__
            )
            modules = {
                "numpy": numpy,
                "control_profiling": SimpleNamespace(profiler=profiler),
            }
            with (
                patch.dict(sys.modules, modules),
                patch.object(worker, "time", clock),
            ):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "failed fit"):
                        worker.measure(model, 2, 2, 1, profile=True)
                    self.assertEqual(events, ["fit", "fit", "start", "fit", "stop"])
                else:
                    params, timing = worker.measure(model, 2, 2, 1, profile=True)
                    self.assertEqual(
                        events, ["fit", "fit", "start", "fit", "fit", "stop"]
                    )
                    self.assertEqual(params, 5)
                    self.assertEqual(timing["times_ns"], [1_000_000, 1_000_000])
                    self.assertEqual(timing["warmups"], 1)

    def test_worker_observes_before_export_and_requires_audit(self):
        student = Mock()
        model = student.Student.return_value
        model.first.return_value = Mock(tolist=lambda: fit("JAX")["first"]), 1.0
        student.prepare.return_value = ("prepared", None, 0)
        record = fit("JAX") | {"source": "children", "policy_batches": [0] * 4}
        device = SimpleNamespace(platform="gpu", device_kind="test")
        loader = Mock(return_value=("initial", None))
        modules = {
            "jax": SimpleNamespace(__version__="test", devices=lambda: [device]),
            "training_record": SimpleNamespace(BATCH=32, load=lambda _: record),
            "replay_jax": SimpleNamespace(load_device_weights=loader),
            "othello_fit": SimpleNamespace(student=student),
            "othello_net": Mock(),
        }
        timing = {
            k: v
            for k, v in record.items()
            if k
            in (
                "first_fit_ns",
                "warmup_ms",
                "warmup_ns",
                "warmups",
                "times_ns",
                "start_unix_ns",
                "end_unix_ns",
                "repeat_loss_max_spread",
                "losses",
            )
        }
        args = ["archive", "2", "2", "--warmup-ms", "1", "--observe"]
        for message in ["", "other\n", "audit\n"]:
            reply, output = io.StringIO(message), io.StringIO()

            def export(_, output=output, reply=reply, message=message):
                self.assertEqual(output.getvalue(), "fit-done\n")
                self.assertEqual(reply.tell(), len(message))
                return Mock(tolist=lambda: record["final"])

            student.export.side_effect = export
            with (
                patch.dict(sys.modules, modules),
                patch.object(sys, "stdin", reply),
                patch.object(worker, "measure", return_value=("trained", timing)),
                redirect_stdout(output),
                redirect_stderr(io.StringIO()),
            ):
                if message != "audit\n":
                    with self.assertRaisesRegex(ValueError, "audit request"):
                        worker.main(args)
                    student.export.assert_not_called()
                    model.first.assert_not_called()
                    continue
                worker.main(args)
            self.assertEqual(loader.call_args.args[1], "weights")
            row = driver.read_fit(output.getvalue().splitlines()[1], DIGEST, "jax")
            self.assertEqual(row["final"], record["final"])

    def test_incompatible_instruments_rejected_before_loading_backends(self):
        for flags in [["--profile", "--observe"], ["--profile", "--device", "cpu"]]:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                worker.main(["archive", "1", *flags])


if __name__ == "__main__":
    unittest.main()
