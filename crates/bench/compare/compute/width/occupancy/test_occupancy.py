"""Test policy feedback and inference without using archived observations."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from graph import Audit, evaluate, optimal, reachable
from record import coverage
from report import bounded, changed, risk, upper
from review import check_files
from study import BOUND, STATES, WIDTH, allocate, configs


class Deployment(unittest.TestCase):
    def test_new_reachable_state_reverses_gain(self):
        # Zero stays put. Moving opens a bad continuation under the candidate map.
        graph = [[(0, ((0, 0.9),)), (1, ((1, 0.9),))], [(0, ()), (-2, ())]]
        zero = (0, 0)
        other = (1, 1)
        self.assertEqual(reachable(graph, zero, 0), 1)
        self.assertEqual(reachable(graph, other, 0), 3)
        self.assertEqual(evaluate(graph, other, 0), [1.0, 0.9])
        self.assertAlmostEqual(evaluate(graph, other)[0], -0.8)
        self.assertAlmostEqual(optimal(graph, (1, 0))[0], 1.0)
        with self.assertRaises(ValueError):
            optimal(graph, other)
        audit = Audit.__new__(Audit)
        audit.truth = graph
        audit.start = 0
        audit.values = evaluate(graph, zero)
        audit.old = evaluate(graph, zero, 0)
        audit.start_value = 0.0
        audit.cache = {}
        actual, _, frozen, _ = audit.deploy(other)
        self.assertLess(actual, 0)
        self.assertGreater(frozen, 0)

    def test_unreachable_changes(self):
        a = SimpleNamespace(choices=(0, 0), reachable=1)
        b = SimpleNamespace(choices=(0, 1), reachable=1)
        c = SimpleNamespace(choices=(1, 1), reachable=3)
        self.assertEqual(changed(a, b), (True, False))
        self.assertEqual(changed(a, c), (True, True))
        self.assertEqual(changed(b, b), (False, False))

    def test_risk_endpoints(self):
        self.assertGreater(upper(0, 124), 0.05)
        self.assertLess(upper(0, 125), 0.05)
        self.assertLess(upper(31, 1024), 0.05)
        self.assertGreater(upper(32, 1024), 0.05)
        self.assertFalse(risk((0, 0), (200, 0))[-1])
        self.assertFalse(risk((0, 0), (0, 0))[-1])
        self.assertFalse(risk((0, 10), (800, 100))[-1])
        self.assertTrue(risk((0, 0), (62, 63))[-1])

    def test_rare_extreme_loss(self):
        for r in BOUND.values():
            self.assertEqual(bounded([r, -r], r), -r)
            self.assertLess(bounded([0.006 * r] * 1024, r), 0)
            self.assertGreater(bounded([0.007 * r] * 1024, r), 0)
            with self.assertRaises(ValueError):
                bounded([-2 * r], r)
        self.assertLess(bounded([0.05] * 1024, 340), 0)

    def test_allocations(self):
        for task, n in STATES.items():
            self.assertEqual(len(configs(task)), 8 if WIDTH[task] == 4 else 16)
            d = [0, 2, 1] + [0] * (n - 3)
            g = [5, 2, 1] + [0] * (n - 3)
            for b in (8, 16):
                joint = allocate("joint", b, d, g, 99)
                self.assertEqual(joint[1:3], (32, 32))
                self.assertEqual(joint, allocate("direct", b, d, g, 99))
                self.assertEqual(sorted(joint), sorted(allocate("random", b, d, g, 99)))
                self.assertEqual(sum(joint), n * b)
                for a in ("floor", "balanced"):
                    q = allocate(a, b, d, g, 99)
                    self.assertEqual(sum(q), n * b)
                    self.assertGreaterEqual(min(q), b // 2)
                    self.assertLessEqual(max(q), 32)
                self.assertEqual(
                    allocate("joint", b, d, [0] * n, 51),
                    allocate("random", b, d, g, 51),
                )

    def test_order_and_missing_graphs(self):
        coverage([2.0, 1.0, 1.0], 5)
        with self.assertRaises(ValueError):
            coverage([2.0, 1.0, 1.0], 6)
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            check_files(Path(d), ["blind-a"])


if __name__ == "__main__":
    unittest.main()
