"""Synthetic tests for paired paths and tail accounting without experimental inputs."""

import io
import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import audit_coverage as audit
import costs
import coverage_data as c
import effects as f


class CoverageTests(unittest.TestCase):
    def test_family(self):
        for task in c.TASKS:
            family = list(f.contrasts(task))
            self.assertEqual(len(set(family)), 90)
            kinds = Counter(k for k, _, _ in family)
            self.assertEqual(kinds["schedule"], 20)
            self.assertEqual(kinds["target"], 12)
            self.assertEqual(kinds["table"], 27)
            self.assertEqual(len(c.TASKS) * len(c.BUDGETS) * len(family), 360)
            self.assertEqual(
                len(c.TASKS) * len(c.BUDGETS) * (kinds["schedule"] + kinds["target"]),
                128,
            )

    def test_accounting(self):
        self.assertEqual(costs.workload(), (1232, 5376, 1070, 8))
        self.assertEqual(len(set(costs.TIMER_KEYS)), 661)
        self.assertEqual(len(list(c.table_order())), 10)
        self.assertEqual(len(list(c.network_order())), 26)
        for t in c.BUDGETS:
            for m in (1, 2):
                self.assertEqual(c.length(f"C{m}", t), (t, t))
                self.assertEqual(c.length(f"R{m}", t), (t, m * t // 3))
                self.assertEqual(c.length(f"L{m}", t), (m * t // 3, m * t // 3))
                self.assertEqual(c.length(f"L{m}", t)[0] % 28, 0)

    def test_masks_and_equal_inputs(self):
        base = next(c.jobs("development", "20" * 16))
        masks = [base.mask(m).supported() for m in (1, 2, 3)]
        for m, mask in enumerate(masks, 1):
            self.assertEqual(sum(mask), 30 * m)
            self.assertTrue(all(any(mask[j::18]) for j in range(18)))
        self.assertTrue(all(a <= b <= z for a, b, z in zip(*masks, strict=True)))
        # An invented nonempty cell at an unsupported pair must fail numerical replay.
        with self.assertRaises(ValueError):
            c.m.read_cells(
                io.BytesIO(c.m.CELL.pack(0.0, 0, 112) * 90), base.mask(1), 112, [0] * 90
            )

    def test_selection_is_frozen_on_all(self):
        key = ("recovery", 336)
        fixed = {(*key, "C1", "all"): "swa5", (*key, "R1", "seen"): "ema25"}
        choices = f.neural("R1", "seen", fixed, key)
        self.assertEqual(choices["K"], "swa5")
        self.assertEqual(choices["tuned"], "ema25")
        self.assertEqual(f.neural("L1", "seen", fixed, key), {"W": "W", "F": "F"})

    def test_return_recurrence(self):
        for task in c.TASKS:
            for pi in (
                bytes(96),
                bytes(range(3)) * 32,
                bytes((i // 5 + 2) % 3 for i in range(96)),
            ):
                values = f.value(task, pi)
                direct = c.m.evaluate_gap(task, pi)
                for u, v in zip(values, direct, strict=True):
                    self.assertAlmostEqual(u, v, places=12)
                self.assertTrue(0 <= values[3] <= 1)
            self.assertGreater(f.extrema(task)[0], 0)

    def test_mcnemar(self):
        self.assertEqual(f.mcnemar(0, 0), 1.0)
        self.assertEqual(f.mcnemar(2, 2), 1.0)
        self.assertEqual(f.mcnemar(2, 8), 112 / 1024)
        self.assertEqual(f.mcnemar(8, 2), 112 / 1024)
        self.assertLess(f.mcnemar(15, 0), f.HARM)
        self.assertGreater(f.mcnemar(14, 0), f.HARM)
        self.assertEqual(f.mcnemar(1024, 1024), 1.0)

    def test_harm_is_paired(self):
        key = ("recovery", 336, "schedule", "R1_all_F", "C3_all_F")
        values = {
            "R1_all_F": [-0.04] * 2 + [0.0] * (f.N - 2),
            "C3_all_F": [-0.06] * 17 + [0.0] * (f.N - 17),
            "C3_local": [0.0] * f.N,
            "R1_local": [-0.08] * f.N,
        }
        matched = f.harm(key, values)
        fixed = f.harm(key, values, True)
        self.assertEqual(matched[6:10], (f.N - 17, 0, 0, 17))
        self.assertEqual(fixed[6:10], (f.N - 17, 2, 0, 15))
        self.assertEqual(matched[-1], "fewer")
        self.assertEqual(fixed[-1], "descriptive")

    def test_risk_and_zero_variance(self):
        self.assertEqual(f.gate(0.0, 0.0, 0.0, 0.0, 0.001, 0.001), "zero_variance")
        self.assertEqual(
            f.gate(0.0006, 0.001, 0.002, 0.001, 0.011, 0.012), "forward_risk"
        )
        self.assertEqual(f.gate(-0.0002, 0.0004, 0.0, 0.001, 0.001, 0.001), "parity")
        self.assertLess(f.upper(4, f.N), 0.01)
        self.assertGreater(f.upper(5, f.N), 0.01)
        for k in (0, 4, 50, 250):
            p = f.upper(k, f.N)
            total = math.fsum(
                math.exp(
                    math.log(math.comb(f.N, j))
                    + j * math.log(p)
                    + (f.N - j) * math.log1p(-p)
                )
                for j in range(k + 1)
            )
            self.assertAlmostEqual(total, f.Z_TAIL, places=13)
        with self.assertRaises(ValueError):
            f.summarize_pair(("throughput",), [math.nan] * f.N)

    def test_archive_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                audit.inventory(root)
            for name in c.FILES:
                (root / name).write_bytes(b"toy")
            original = audit.inventory(root)
            (root / c.FILES[0]).write_bytes(b"other")
            self.assertNotEqual(original, audit.inventory(root))
            with self.assertRaises(ValueError):
                audit.check(root, fresh=True)
            (root / "extra").touch()
            with self.assertRaises(ValueError):
                audit.inventory(root)


if __name__ == "__main__":
    unittest.main()
