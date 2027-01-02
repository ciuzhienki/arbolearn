"""Bind queue evidence to the correct workers, replay and launch counts."""

import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cubecl"))

from queue_traces import dispatch, validate


class QueueEvidence(unittest.TestCase):
    def setUp(self):
        common = {"workers": 1, "machine": "x86_64", "affinity": [4]}
        self.report = dict(
            common,
            program_sha256="a" * 64,
            accelerator=["GPU, 1.0"],
            reference_sha256="b" * 64,
            cubecl_environments={"rust": "a", "reference": "b"},
        )
        evidence = {
            "workload_sha256": "c" * 64,
            "replay_sha256": "d" * 64,
            "spec": {"steps": 3},
            "build": {"cube_lt": True},
        }
        self.trial = dict(evidence, reference_build=evidence["build"])
        self.trace = {
            **common,
            **deepcopy(evidence),
            "program_sha256": "b" * 64,
            "cubecl_environments": {"rust": "b"},
            "scope": "warm",
            "backend": "rust",
            "operation": "train",
            "repeat": 2,
            "warmup": 4,
            "transfers": {"dtoh": {"bytes": 24, "calls": 2}},
            "payload": {
                "required_bytes": {"htod": 0, "dtoh": 24},
                "extra_bytes": {"htod": 0, "dtoh": 0},
            },
            "checked_kernels": {"activation_": 6},
            "kernels": {"calls": 6},
            "kernel_breakdown": {
                "activation_a": {"calls": 2},
                "activation_b": {"calls": 4},
            },
        }

    def check(self, **changes):
        validate(self.report, self.trial, "reference", self.trace | changes)

    def test_reference_uses_the_other_program_and_affinity_must_match(self):
        self.check()
        with self.assertRaisesRegex(ValueError, "program_sha256"):
            validate(self.report, self.trial, "rust", self.trace)
        for key, value in [
            ("affinity", [3]),
            ("scope", "cold"),
            ("cubecl_environments", {"rust": "a"}),
            ("replay_sha256", "e" * 64),
            ("build", {"cube_lt": False}),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.check(**{key: value})

    def test_rejects_unknown_driver_and_non_integer_capture_counts(self):
        self.check(accelerator=["GPU, 1.0"])
        for card in (None, ["GPU, 2.0"]):
            with self.assertRaisesRegex(ValueError, "accelerator"):
                self.check(accelerator=card)
        for count in (False, True, 1.5, 0, -1):
            with self.assertRaisesRegex(ValueError, "warm capture"):
                self.check(warmup=count)

    def test_symbol_families_preserve_the_per_specialization_counts(self):
        def breakdown(a, b, suffix):
            return dispatch(
                {
                    "kernel_breakdown": {
                        "step_1234abcd": {"calls": a},
                        "step_" + suffix: {"calls": b},
                    }
                }
            )

        self.assertEqual(breakdown(7, 2, "abcd1234"), breakdown(2, 7, "87654321"))
        self.assertNotEqual(breakdown(7, 2, "abcd1234"), breakdown(3, 6, "87654321"))
        self.assertNotEqual(breakdown(7, 2, "abcd1234"), breakdown(7, 2, "other"))

    def test_detects_the_wrong_kernel_even_with_the_same_launch_count(self):
        with self.assertRaisesRegex(ValueError, "activation_"):
            self.check(kernel_breakdown={"another_kernel": {"calls": 6}})

    def test_counts_all_transfers_and_checks_the_fit_boundary(self):
        for transfers in [
            {"dtoh": {"bytes": 24, "calls": 6}},
            {"dtoh": {"bytes": 32, "calls": 2}},
            self.trace["transfers"] | {"htod": {"bytes": 8, "calls": 1}},
        ]:
            with (
                self.subTest(transfers=transfers),
                self.assertRaisesRegex(ValueError, "loss vector"),
            ):
                self.check(transfers=transfers)
