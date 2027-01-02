"""Offline acceptance and corruption checks for the current CUDA window."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import verify as audit


class Window(unittest.TestCase):
    def setUp(self):
        case = "soft-tiny"
        self.losses = [0.0] * 1090
        self.pair = {"trial": {"case": case, "seed": 8301}, "checks": []}
        self.checks = []
        previous = 0
        for step in audit.STEPS:
            expected = {"step": step, "quality": [0.5, 0.25]}
            row = {"step": step, "quality": 0.5, "clock": step if step < 1090 else None}
            for name, size in {"losses": step - previous, **audit.sizes(case)}.items():
                if name != "losses":
                    row[name] = [0.0] * size
                expected[name] = {"digests": [audit.sha(bytes(4 * size)), "f" * 64]}
            self.pair["checks"].append(expected)
            self.checks.append(row)
            previous = step

    def compare(self):
        return list(audit.match(self.pair, self.losses, self.checks))

    def test_archived_observations_and_zero_fixture(self):
        self.assertEqual([len(v) for v in audit.verify().values()], [12] * 3)
        self.assertEqual(len(self.compare()), 4)

    def test_boundary_and_restored_updates(self):
        for index, step in ((32, 33), (33, 129), (129, 1089), (1089, 1090)):
            self.losses[index] = -0.0
            with self.assertRaisesRegex(ValueError, f"step {step}: different losses"):
                self.compare()
            self.losses[index] = 0.0
        self.losses.append(0.0)
        with self.assertRaisesRegex(ValueError, "loss count"):
            self.compare()

    def test_corrupted_clock_quality_or_state(self):
        self.checks[2]["clock"] = 1088
        with self.assertRaisesRegex(ValueError, "clock"):
            self.compare()
        self.checks[2]["clock"] = 1089
        for field in ("moments", "scores", "weights"):
            self.checks[-1][field][-1] = 1.0
            with self.assertRaisesRegex(ValueError, f"1090: different {field}"):
                self.compare()
            self.checks[-1][field][-1] = 0.0
        self.checks[-1]["quality"] = 0.25
        with self.assertRaisesRegex(ValueError, "quality"):
            self.compare()

    def test_new_run_needs_matching_worker_versions_and_coverage(self):
        with TemporaryDirectory(dir=audit.HERE) as tmp:
            raw = Path(tmp)
            worker = raw / "worker"
            worker.write_bytes(b"distinct binary")
            (raw / "worker.sha256").write_text(audit.sha(worker.read_bytes()) + "\n")
            with self.assertRaisesRegex(ValueError, "worker"):
                audit.verify(raw)
            (raw / "versions.txt").write_text("wrong toolchain")
            with self.assertRaisesRegex(ValueError, "versions"):
                audit.verify(raw, worker)
            (raw / "versions.txt").write_bytes(audit.reference()[1])
            with self.assertRaisesRegex(ValueError, "coverage"):
                audit.verify(raw, worker)


if __name__ == "__main__":
    unittest.main()
