# usage: python3 -BS test_design.py
"""Small checks with artificial roots and a synthetic scorer."""

import struct
import unittest
from decimal import localcontext
from types import SimpleNamespace
from unittest.mock import patch

import audit_design as audit
import review_design as report
import worker

FAKE = SimpleNamespace(
    top=1, uniform=0, gap=1, evaluate=lambda policy: (0.5, 0.3, 0.4, len(policy))
)


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orders = {}
        for layout in worker.LAYOUTS:
            plan = worker.design(layout)
            audit.audit_design(layout, plan)
            cls.orders[layout] = plan[0]

    def test_exact_design(self):
        layout = worker.LAYOUTS[0]
        order, stats = worker.design(layout)
        order[1] = (order[1] + 1) % 30
        with self.assertRaisesRegex(ValueError, "determinant choice"):
            audit.audit_design(layout, (order, stats))

    def test_observations(self):
        root = "e" * 64
        with localcontext() as context, patch.object(audit, "env", return_value=FAKE):
            context.prec = 44
            for task in worker.TASKS:
                row, meta = worker.block((root, "X", task, self.orders, 1))
                self.assertGreater(meta[-1], 0)
                layout, logs, used = audit.replay(root, task, 0, self.orders, row)
                self.assertGreaterEqual(used, 720)
                readings, peak = audit.assess(layout, logs, row, task)
                self.assertLess(peak, 1e-10)
                self.assertEqual([x[-2:] for x in readings[4:6]], [(90, 30)] * 2)
                for k in [4, 5]:
                    weights = worker.model(worker.features(layout), logs[k])
                    self.assertEqual(
                        struct.pack("<36d", *(v for r in weights for v in r)),
                        row[35 + k * 288 : 35 + (k + 1) * 288],
                    )
            corrupt = row[:3] + bytes(32) + row[35:]
            with self.assertRaisesRegex(ValueError, "paired observations"):
                audit.replay(root, task, 0, self.orders, corrupt)

    def test_unobserved(self):
        layout = worker.LAYOUTS[0]
        log = [(0, 0, 0)] * 90
        log[0] = (2, -4, 1)
        with localcontext() as context:
            context.prec = 44
            weights = list(audit.coefficients(layout, log))
            self.assertEqual(weights[1], [0] * 6)
            self.assertEqual(weights[-1], [0] * 6)
            self.assertLess(weights[0][0], 0)
            self.assertGreater(weights[3][0], 0)
        with self.assertRaisesRegex(ValueError, "elimination"):
            worker.verify(
                [[float(i == j) for i in range(6)] for j in range(6)], [0] * 6, [1] * 6
            )

    def test_claims(self):
        effect = SimpleNamespace(z=[0.03] * 160, tail=-0.05, excess=4)
        self.assertTrue(report.gate([effect] * 4, 0.02)[-1])
        self.assertFalse(report.gate([effect] * 4, 0.04)[-1])
        effect.tail = -0.051
        self.assertFalse(report.gate([effect] * 4, 0.02)[-1])
        effect.tail, effect.excess = 0, 5
        self.assertFalse(report.gate([effect] * 4, 0.02)[-1])

    def test_tables(self):
        good = (0.7, 0.7, 0.3, 34, 90, 30)
        bad = (0.4, 0.4, 0.6, 18, 60, 30)
        with patch.object(audit, "env", return_value=FAKE):
            out = report.outcomes(
                {t: [[bad] * 4 + [good] * 4] * 160 for t in worker.TASKS}
            )
        self.assertEqual(len(out["pairs.tsv"].splitlines()), 41)
        rows = out["summary.tsv"].splitlines()[1:]
        self.assertEqual(len(rows), 10)
        for row in rows:
            fields = row.split()
            self.assertEqual(fields[-1], "1" if fields[1] == "B" else "0")
        self.assertAlmostEqual(report.upper(0, 160, 0.05), 1 - 0.05 ** (1 / 160))


if __name__ == "__main__":
    unittest.main()
