"""Check memory reporting on workers with and without access to peer counters."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "crates/device/bench"))
import _isolated
import control
import control_profiling as profiling


class HostMemory(unittest.TestCase):
    def setUp(self):
        self.present = {
            "peak_mib": 6.0,
            "resident_mib": 7.0,
            "anonymous_mib": 3.25,
            "anon_huge_mib": 0.0,
        }
        self.unknown = dict.fromkeys(self.present)
        self.worker = SimpleNamespace(pid=42)
        self.read = self.enterContext(patch.object(_isolated, "process_memory"))
        self.ask = self.enterContext(patch.object(control, "call"))

    def test_old_workers_need_no_new_request(self):
        self.read.return_value = self.unknown
        self.assertEqual(
            control.memory(self.worker, False),
            self.unknown | {"gpu_resident_mib": None},
        )
        self.read.assert_called_once_with(42)
        self.ask.assert_not_called()

    def test_external_sample_has_priority_even_at_zero(self):
        self.worker.host_memory = True
        self.read.return_value = self.present
        self.assertEqual(profiling.worker_memory(self.worker, self.ask), self.present)
        self.ask.assert_not_called()
        self.read.return_value = self.unknown | {"anon_huge_mib": 0.0}
        self.ask.return_value = self.present | {"anon_huge_mib": 2.0}
        self.assertEqual(profiling.worker_memory(self.worker, self.ask), self.present)
        self.ask.assert_called_once_with(self.worker, "host_memory")

    def test_missing_counters_stay_unknown(self):
        self.worker.host_memory = True
        self.read.return_value = self.unknown
        self.ask.return_value = self.unknown
        self.assertEqual(profiling.worker_memory(self.worker, self.ask), self.unknown)

    def test_same_counter_source_in_worker(self):
        self.read.return_value = self.present
        self.assertEqual(profiling.self_memory(), self.present)
        self.read.assert_called_once_with("self")

    def test_invalid_reports_fail(self):
        self.worker.host_memory = True
        self.read.return_value = self.unknown
        for value in (True, -0.5, float("inf"), float("nan"), "3.5"):
            self.ask.return_value = self.present | {"peak_mib": value}
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "counter"),
            ):
                profiling.worker_memory(self.worker, self.ask)
        for bad in ({}, [], self.unknown | {"unknown": 0}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "fields"):
                profiling.worker_memory(self.worker, Mock(return_value=bad))
