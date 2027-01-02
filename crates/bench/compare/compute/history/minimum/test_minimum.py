# usage: python3 -BS test_minimum.py
"""Exercise the operator, tuning, panel binding, and paired decision without records."""

import math
import unittest

import check_minimum as check
import measure as m


class TestMinimum(unittest.TestCase):
    def test_double_not_ordered(self):
        o = [1.0, 0.5, -1.0]
        for f, d, minimum in [
            ([2.0, 0.0, -1.0], 2.0, 1.0),
            ([0.0, 2.0, -1.0], 0.0, 0.5),
        ]:
            self.assertEqual(check.label("D", o, f), d)
            self.assertEqual(check.label("M", o, f), minimum)
            self.assertLessEqual(minimum, check.label("Q", f, f))
        self.assertEqual(check.label("D", [1.0, 1.0, 0.0], [0.0, 1.0, 3.0]), 0.0)
        self.assertEqual([check.label(k, o, o) for k in "SQDM"], [1.0] * 4)

    def test_unique(self):
        sample = {t: [4096, 8192, 12288, 16384] for t in m.run.TASKS}
        periods = {t: ["S1", "S1", "M14"] for t in sample}
        self.assertEqual(len(m.run.ARMS), 13)
        jobs = list(m.run.jobs("a", sample, periods))
        self.assertEqual(len(jobs), 96)
        self.assertEqual(jobs[0][7:], ["S1", "Q14", "D14", "M14"])
        self.assertEqual(jobs[1][7:], ["Q14", "D14", "M14", "S1"])
        self.assertEqual(m.lag.choose([1.0, 1.0 + 1e-11], range(2)), 0)
        self.assertEqual(m.lag.choose([1.0, 1.0 + 2e-10], range(2)), 1)

    def test_gate(self):
        v = [(0.0,)] * 96
        a = [(0.01,)] * 96
        self.assertEqual(m.contrast(a, v, True)[-1], 1)
        a[0] = (-0.025,)
        self.assertEqual(m.contrast(a, v, True)[6], 1)
        self.assertEqual(m.contrast(a, v, True)[-1], 0)
        self.assertEqual(m.contrast(a, v, False)[-1], "")
        with self.assertRaises(ValueError):
            m.contrast(v[:95], v[:95], True)

    def test_two_sided_coverage(self):
        def integral(theta):
            area = theta
            for n in range(2, 95, 2):
                area = (
                    math.sin(theta) * math.cos(theta) ** (n - 1) + (n - 1) * area
                ) / n
            return area

        p = integral(math.atan(m.T95 / math.sqrt(95))) / integral(math.pi / 2)
        self.assertAlmostEqual(p, 1 - 0.05 / 8)

    def test_shift(self):
        for task in m.run.TASKS:
            source = m.law(task, (0.25,), False)
            shifted = m.law(task, (0.25,), True)
            self.assertEqual(len(source), 18)
            for i, ((_, p), (_, q)) in enumerate(zip(source, shifted, strict=True)):
                self.assertEqual(q, 0 if i >= 12 else 0.15 + 0.70 * p)
            self.assertEqual(source, m.lag.exact_table(task, (0.25,)))


if __name__ == "__main__":
    unittest.main()
