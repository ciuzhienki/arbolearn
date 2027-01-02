"""A drift check pairs each model snapshot with exactly one group of losses."""

import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[1] / "python" / "othello_fit"),
]

import trace_student
import worker
from test_student_check import fit


def groups(trainer):
    data = fit(trainer)
    common = {
        field: data[field]
        for field in (
            "trainer",
            "width",
            "batch",
            "steps",
            "blocks",
            "group_steps",
            "groups",
            "separate_values",
            "augmentation",
            "rate",
            "epsilon",
        )
    }
    return [
        {
            **common,
            "weights": data[vector],
            "step": end,
            "losses": data["losses"][end - 2 : end],
        }
        for vector, end in (("first", 2), ("final", 4))
    ]


def encode(rows):
    return [json.dumps(row) + "\n" for row in rows]


class StudentTraceTest(unittest.TestCase):
    def test_peak_coordinates_and_losses_use_global_units(self):
        rust, jax = groups("Student"), groups("JAX")
        rust[1]["weights"][27] += 0.5
        jax[1]["losses"][1] += 0.125
        result = trace_student.compare(encode(rust), encode(jax), 2)
        a, b = result["checkpoints"]
        for name, frames in (("rust", rust), ("jax", jax)):
            expected = {
                "losses": frames[0]["losses"] + frames[1]["losses"],
                "final": frames[1]["weights"],
            }
            for key, values in expected.items():
                encoded = struct.pack(f"<{len(values)}f", *values)
                self.assertEqual(
                    result["f32_sha256"][name][key], hashlib.sha256(encoded).hexdigest()
                )
        self.assertEqual(a["weights"]["max_abs"], 0)
        self.assertEqual(b["losses"]["max_step"], 4)
        self.assertEqual(b["losses"]["max_abs"], 0.125)
        self.assertEqual(b["weights"]["max_index"], 27)
        self.assertEqual(b["weights"]["layers"]["blocks.0.second"]["max_abs"], 0.5)

    def test_reject_duplicate_or_partial_streams_and_nonfinite_data(self):
        left, right = encode(groups("Student")), encode(groups("JAX"))
        for x, y in (
            ([], []),
            (left[:1], right[:1]),
            (left, right[:1]),
            (left[1:], right),
            (left[::-1], right),
            (left * 2, right * 2),
            (left, [right[0].replace("{", '{"step":2,'), right[1]]),
        ):
            with self.assertRaises(ValueError):
                trace_student.compare(x, y, 2)
        for field, bad in (
            ("step", 4.0),
            ("trainer", "Student"),
            ("rate", 0.002),
            ("augmentation", None),
            ("groups", True),
            ("steps", 8),
            ("extra", 0),
            ("weights", []),
            ("losses", [-1.0, 1.0]),
            ("losses", [float("nan"), 1.0]),
        ):
            rows = groups("JAX")
            rows[1][field] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                trace_student.compare(left, encode(rows), 2)

    def test_audit_uses_only_complete_groups_with_a_following_batch(self):
        rust, jax = groups("Student"), groups("JAX")

        def observe(work, completed, left, right):
            self.assertEqual(completed, 2)
            self.assertEqual(work["steps"], 4)
            self.assertEqual(left, rust[0]["weights"])
            self.assertEqual(right, jax[0]["weights"])
            return {"update": completed + 1}

        history = trace_student.compare(encode(rust), encode(jax), 2, probe=observe)
        a, b = history["checkpoints"]
        self.assertEqual(a["next_batch"], {"update": 3})
        self.assertNotIn("next_batch", b)

    def test_verify_every_timed_process_and_digest(self):
        metrics = trace_student.compare(
            encode(groups("Student")), encode(groups("JAX")), 2
        )
        identity = {
            "record_sha256": "a5" * 32,
            "program_sha256": "c3" * 32,
            "deterministic_ops_requested": True,
        }
        metrics.update(identity)

        def pair():
            arms = {"rust": fit("Student"), "jax": fit("JAX")}
            for name, arm in arms.items():
                arm["f32_sha256"] = metrics["f32_sha256"][name].copy()
            return dict(arms=arms, order=list(arms), **identity)

        run = dict(identity, order=[["rust", "jax"]] * 2)
        report = {"run": run, "pairs": [pair(), pair()]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "run.json").write_text(json.dumps(run))
            for i, row in enumerate(report["pairs"]):
                (path / f"pair-{i}.json").write_text(json.dumps(row))
            self.assertEqual(trace_student.timed_report(path), report)
            (path / "pair-3.json").write_text("{}")
            with self.assertRaises(ValueError):
                trace_student.timed_report(path)
        self.assertEqual(trace_student.verify_fit(metrics, report), 2)
        for path, value in (
            (["run", "program_sha256"], "a5" * 32),
            (["pairs", 0, "deterministic_ops_requested"], False),
            (["pairs", 0, "program_sha256"], "a5" * 32),
            (["pairs", 1, "arms", "rust", "losses", 0], 1.01),
            (["pairs", 0, "arms", "jax", "record_sha256"], "b4" * 32),
            (["pairs", 1, "arms", "rust", "f32_sha256", "final"], "a3" * 32),
            (["pairs", 1, "arms", "jax", "group_steps"], 1),
            (["pairs"], []),
            (["pairs"], [pair()]),
        ):
            copy = json.loads(json.dumps(report))
            obj = copy
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                trace_student.verify_fit(metrics, copy)

    def test_workers_must_use_the_same_unmodified_input(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "record.json"
            source.write_bytes(b"{}")

            def overwrite(command, **kwargs):
                self.assertEqual(command[-1], "--trace")
                copy = command[-3]
                self.assertNotEqual(copy, source)
                copy.write_bytes(b"changed")

            with (
                patch.object(trace_student.subprocess, "run", side_effect=overwrite),
                self.assertRaisesRegex(ValueError, "input changed"),
            ):
                trace_student.run(Path(sys.executable), source, 2)

    def test_tracing_never_accepts_timing_options(self):
        with redirect_stderr(io.StringIO()), patch.object(worker, "run") as run:
            for options in (["--profile"], ["--observe"], ["--warmup-ms", "0"], ["2"]):
                with self.assertRaises(SystemExit):
                    worker.main(["archive", "2", *options, "--trace"])
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
