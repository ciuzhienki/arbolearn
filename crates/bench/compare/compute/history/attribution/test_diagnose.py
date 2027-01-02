# usage: python3 -BS test_diagnose.py
"""Check the accounting, rank checks, and exact menu bound without archives."""

import unittest
from decimal import localcontext

import diagnose as d


class Attribution(unittest.TestCase):
    def test_design(self):
        with localcontext() as ctx:
            ctx.prec = 44
            anchors = (0, 2, 6, 7, 8)
            for task in d.TASKS:
                q, dropped = d.expected(task, anchors, None, 0)
                self.assertFalse(dropped)
                # Uniform rescaling leaves an unpenalized projection unchanged.
                self.assertEqual(q, d.expected(task, anchors, ((1, 1, 1),) * 30, 0)[0])
            missing = ((256, 0, 0),) * 30
            self.assertTrue(d.expected("buffer", anchors, missing)[1])
            with self.assertRaisesRegex(ValueError, "unusable design"):
                d.expected("buffer", anchors, missing, 0)

    def test_order(self):
        env = d.process("throughput", "shift")
        rows = d.menus("throughput", d.POSITIONS[2], True)
        self.assertEqual(len(rows), 729)
        for i in (0, 1, 42, 249, 728):
            rule = [i // 3**j % 3 for j in reversed(range(6))]
            values, _ = env.values(rule * 8)
            self.assertAlmostEqual(float(rows[i]), sum(values[12:14]) / 2, places=13)

    def test_information(self):
        _, top, new, unchanged, gap, left, right, bound, _ = d.bound("buffer")
        self.assertAlmostEqual(gap, new - unchanged)
        self.assertAlmostEqual(bound, (top - left + new - right) / 2)
        self.assertGreater(bound, 0)
        self.assertLess(bound, gap / 2)
        self.assertGreater(right, unchanged)

    def test_cancellation(self):
        m = d.process("buffer", "source")
        x, y = m.top, m.uniform
        rows = [((y, x, y, x, x, x), True), ((x, y, x, x, x, x), False)] * (d.N // 2)
        ref = {"mean": (x + y) / 2, "low10": y, "worst": y, "high": d.N // 2}
        steps = list(d.summarize("buffer", 1, "source", rows, ref))
        self.assertEqual(steps[0][8], 0)
        self.assertEqual(steps[0][14:16], (80, 80))
        self.assertAlmostEqual(sum(r[8] for r in steps), (x - y) / 2)
        with self.assertRaisesRegex(ValueError, "published mean"):
            list(d.summarize("buffer", 1, "source", rows, ref | {"mean": x}))


if __name__ == "__main__":
    unittest.main()
