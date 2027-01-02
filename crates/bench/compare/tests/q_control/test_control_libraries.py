"""Diagnose CUDA libraries loaded from multiple installations."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "crates/device/bench"))

import _isolated
from control_report import finish, print_cuda_images, worker_starts


class Libraries(unittest.TestCase):
    def test_count_files_not_segments_names_or_hard_links(self):
        files = [
            "01:01 3 /a user/libcublasLt.so.13",
            "01:01 3 /a user/libcublasLt.so.13",
            "01:01 3 /links/libcublasLt.so.13.1",
            "01:02 3 /other/libcublasLt.so.13 (deleted)",
            "01:02 7 /other/libcublas.so.13.1.1.3",
            "01:02 0 /other/libcublas.so",
            "01:02 8 /other/libcublas.so.private",
            "01:02 9 [heap]",
            "01:02 0",
        ]
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(_isolated, "Path", return_value=Path(root)),
        ):
            path = Path(root) / "2/maps"
            path.parent.mkdir()
            self.assertIsNone(_isolated.cuda_libs(2))
            path.write_text("")
            self.assertEqual(_isolated.cuda_libs(2), {})
            for mappings in (files, reversed(files)):
                path.write_text("".join(f"a-b r-xp 0 {f}\n" for f in mappings))
                loaded = _isolated.cuda_libs(2)
                self.assertEqual(
                    loaded,
                    {
                        "cublas": ["libcublas.so.13.1.1.3"],
                        "cublasLt": ["libcublasLt.so.13"] * 2,
                    },
                )
                with redirect_stdout(io.StringIO()) as captured:
                    print_cuda_images("rust", loaded)
                self.assertIn("multiple copies of cublasLt", captured.getvalue())
                self.assertNotIn("libcublas.so", captured.getvalue())
                self.assertNotIn("other", captured.getvalue())

    def test_missing_maps_are_reported_distinctly(self):
        with redirect_stdout(io.StringIO()) as captured:
            print_cuda_images("rust", {})
            self.assertEqual(captured.getvalue(), "")
            print_cuda_images("jax", None)
        self.assertIn("unavailable", captured.getvalue())

    def test_different_peer_images_are_visible_even_without_drift(self):
        lt = {"cublas": ["libcublas.so.13.1.1.3"], "cuda": ["libcuda.so.1"]}
        jax = {
            "cublas": ["libcublas.so.12"],
            "cuda": ["libcuda.so.1"],
            "cudnn": ["libcudnn.so.9"],
        }
        mixed = {"cuda_libs": {"rust": lt, "jax": jax}}
        missing = {"cuda_libs": {"rust": lt, "jax": None}}
        isolated = {"starts": [mixed, missing, mixed]}
        cases = {"isolated": isolated, "shared": mixed, "no_maps": missing}
        output = {"peer": "jax", "results": cases}
        args = SimpleNamespace(
            gate=True, json=None, max_clock_spread=None, max_runnable_share=None
        )
        with redirect_stdout(io.StringIO()) as report:
            self.assertEqual(finish(output, args, [], [], []), 0)
        self.assertIn("libcublas.so.13.1.1.3", report.getvalue())
        self.assertIn("libcublas.so.12", report.getvalue())
        self.assertNotIn("cudnn", report.getvalue())
        self.assertNotIn("cuda_libs_mismatches", output)
        self.assertNotIn("cuda_libs_peer_differences", missing)
        for case, indices in ((isolated, [0, 2]), (mixed, [0])):
            self.assertEqual(case["cuda_libs_peer_differences"], {"cublas": indices})

    def test_reference_compares_filenames_as_multisets(self):
        images = ["libcublas.so.12", "libcublas.so.13"]
        trial = {
            "cuda_libs": {
                "rust": {"cublas": images},
                "reference": {"cublas": images[::-1]},
            }
        }
        output = {"peer": "reference", "results": {"test": trial}}
        args = SimpleNamespace(
            gate=False, json=None, max_clock_spread=None, max_runnable_share=None
        )
        with redirect_stdout(io.StringIO()):
            self.assertEqual(finish(output, args, [], [], []), 0)
            self.assertNotIn("cuda_libs_peer_differences", trial)
            images.append(images[0])
            self.assertEqual(finish(output, args, [], [], []), 0)
        self.assertEqual(trial["cuda_libs_peer_differences"], {"cublas": [0]})

    def test_inconclusive_requires_observed_changes_and_a_timing_gate(self):
        names = ("rust", "jax")
        phase = {name: {"first_ns": 1} for name in names}
        pairs = [
            {"train": phase, "infer": phase, "memory": {}, "setup_ns": {}}
            for _ in range(4)
        ]
        # An absent field and unreadable `procfs` differ from a valid empty map.
        pairs[1]["cuda_libs"] = {"rust": None, "jax": None}
        pairs[2]["cuda_libs"] = {"rust": {}, "jax": None}
        order = [False, True] * 2
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                json=Path(tmp) / "result.json",
                max_clock_spread=None,
                max_runnable_share=None,
            )
            for gate, drift, failures, expected in [
                (True, False, [], 0),
                (True, False, ["slow"], 1),
                (False, True, [], 0),
                (True, True, [], 2),
                (True, True, ["slow"], 2),
            ]:
                args.gate = gate
                images = {"cuda": ["libcuda.so.1"]} if drift else {}
                pairs[3]["cuda_libs"] = {"rust": images, "jax": None}
                trial = worker_starts(pairs, names, order)
                output = {"results": {"lake": trial}}
                self.assertEqual(trial["cuda_libs"], {"jax": None})
                groups = trial["cuda_libs_diagnostics"]
                self.assertEqual(groups["rust"]["missing_pairs"], [0, 1])
                self.assertEqual(groups["jax"]["missing_pairs"], list(range(4)))
                self.assertEqual(groups["jax"]["mapping_groups"], [])
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(finish(output, args, failures, [], []), expected)
                report = json.loads(args.json.read_text())
                self.assertEqual(report["results"]["lake"], trial)
                if expected == 2:
                    self.assertEqual(report["timing_gate_status"], "inconclusive")
                    self.assertEqual(report["cuda_libs_mismatches"], ["lake/rust"])
                else:
                    self.assertNotIn("timing_gate_status", report)
