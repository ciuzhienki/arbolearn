"""Exercise the separate memory census without NVML or worker binaries."""

import json
import threading
import unittest

import residency


class Census(unittest.TestCase):
    def test_baseline_is_local_and_after_is_retained(self):
        sampled = threading.Event()
        released = threading.Event()

        def sample():
            if released.is_set():
                return 12
            if not sampled.is_set():
                sampled.set()
                return 10
            released.set()
            return 34

        stats = residency.measure(sample, lambda: released.wait(timeout=2))
        self.assertEqual((stats["before"], stats["high"], stats["after"]), (10, 34, 12))
        self.assertGreater(stats["samples"], 0)
        self.assertGreater(stats["max_gap_ns"], 0)

    def test_probe_and_child_errors_propagate(self):
        for bad in (None, False, -1, 1.5):
            with self.assertRaisesRegex(RuntimeError, "counter"):
                residency.measure(lambda bad=bad: bad, lambda: None)
        with self.assertRaisesRegex(RuntimeError, "no device"):
            residency.measure(lambda: 10, lambda: None)
        with self.assertRaises(ZeroDivisionError):
            residency.measure(lambda: 10, lambda: 1 / 0)

    def test_protocol_and_failed_checks_survive_replay(self):
        rows = []
        for panel, _, index, arm in residency.plan():
            row = {
                "panel": panel,
                "index": index,
                "arm": arm,
                "ok": index != 3,
                "before": index,
                "after": 11,
                "high": index + index * 2**20,
                "samples": 11,
                "max_gap_ns": 10_700_000,
            }
            rows.append(json.dumps(row))
        self.assertEqual(len(rows), 54)
        groups = residency.summarize(rows)
        self.assertEqual(len(groups), 9)
        for group in groups.values():
            self.assertEqual(group["failed"], [3])
            self.assertEqual(group["samples"], 66)
            self.assertEqual(group["sampled_change_mib"], [1, 3.5, 6])
        for bad in (rows[:-1], rows[::-1], rows + rows):
            with self.assertRaisesRegex(ValueError, "order"):
                residency.summarize(bad)
        for key in ("high", "samples", "max_gap_ns", "ok"):
            with self.assertRaisesRegex(ValueError, "observation"):
                residency.summarize([*rows[:-1], json.dumps({**row, key: 0})])


if __name__ == "__main__":
    unittest.main()
