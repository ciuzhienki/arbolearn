"""Small checks of the archive reader, study design, and family error rate."""

import unittest
from fractions import Fraction as F
from types import SimpleNamespace

import account
import report
import scope
from stages.exact import sequence
from trial import stable


class Audit(unittest.TestCase):
    def test_comparisons(self):
        self.assertEqual((2 * len(report.COMMON) + len(report.LIVE)) * 2, report.FAMILY)
        self.assertGreater(report.adjusted(19), 0.05)
        self.assertLess(report.adjusted(20) * 2, 0.05)
        x = [0.5] * 19 + [1.0] * 5
        self.assertEqual(report.contrast(x, [1.0] * 24, 1.0)[0:3:2], (19, 0))
        x[19] = 0.6
        self.assertEqual(report.contrast(x, [1.0] * 24, 1.0)[2:6], (1, 0.5, 0.5, 0.6))
        with self.assertRaises(ValueError):
            report.contrast(x[:-1], x, 1.0)

    def test_live_product(self):
        job = SimpleNamespace(
            calls=2,
            clocks={"LiveStages": [2] * 4, "LiveJoint2": [3] * 4},
            mse=lambda name: {"Stages2": 1.0, "Unit2": 2.0}[name],
        )
        row = report.compare(
            [job] * 24, {"Joint2": "Unit2"}, "product", "LiveStages", "LiveJoint2", 1.0
        )
        self.assertEqual(row[4], 24)
        self.assertAlmostEqual(row[7], 1 / 3)

    def test_timing(self):
        rows = []
        for outer in (1, 2):
            for direction, names in enumerate((scope.CLOCKS, reversed(scope.CLOCKS))):
                for i, name in enumerate(names):
                    rows.append(f"CLOCK {outer} {direction} {name} {i + 1} 0 0")

        def read(lines):
            return account.timing(lines, 128, 1000, 32, False)

        self.assertEqual(len(read(rows)), len(scope.CLOCKS))
        with self.assertRaises(ValueError):
            read(rows[:-1])
        rearranged = rows.copy()
        rearranged[1], rearranged[2] = rearranged[2], rearranged[1]
        with self.assertRaises(ValueError):
            read(rearranged)
        changes = rows.copy()
        changes[0] = changes[0].replace(" 1 0 0", " 2 0 0")
        self.assertEqual(stable({"rows": rows}), stable({"rows": changes}))
        changes[0] = changes[0][:-1] + "1"
        self.assertNotEqual(stable({"rows": rows}), stable({"rows": changes}))
        with self.assertRaises(ValueError):
            read(changes)

    def test_history(self):
        prefix = "POLICY Signed4 32 .02 .004 2 "
        rest = " -.04 10 0 0 0 0 1 2 0 0"
        _, p = account.policy(prefix + "1" + rest, 32)
        self.assertEqual(p.regressions - p.wrong, 1)
        for wrong in ("3", "-1"):
            with self.assertRaises(ValueError):
                account.policy(prefix + wrong + rest, 32)

    def test_key_validation(self):
        keys = scope.open_keys(scope.PANELS)
        tasks = scope.schedule(keys)
        self.assertEqual(len(tasks), 98)
        self.assertEqual(len({k for *_, args in tasks for k in args[1:]}), 294)
        self.assertEqual(len({args[0] for *_, args in tasks}), 49)
        self.assertEqual(len(scope.earlier()), 48)

    def test_opposing_directions(self):
        q = (F(), F(1, 2) + F(1, 2**53), F(1))
        a = []
        for o in [(0, 1, 2), (2, 1, 0)]:
            _, delta = sequence((1, 1, 1), 1, 7, 4, o, {0: 7, 1: 4, 2: 7}, split=True)
            a.append(sum(p * x for p, x in zip(delta, q, strict=True)))
        self.assertLess(a[0] * a[1], 0)
        self.assertEqual(sum(a) / 2, -F(46_604_955, 417_942_448 * 2**53))


if __name__ == "__main__":
    unittest.main()
