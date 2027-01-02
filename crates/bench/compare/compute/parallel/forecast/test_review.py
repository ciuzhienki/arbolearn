"""Offline fixtures exercise scoring, controls, and gates without the network or logs."""

import math
import unittest

from build import adapter
from evidence import JOBS, SEARCH, Neural, Panel, score
from report import text
from scores import CRITICAL, blocks, cell, errors, gate, interval, method_work, select
from witness import UNIT, rounded


class TestForecast(unittest.TestCase):
    def test_binary32_rounding(self):
        self.assertEqual(rounded(64), 0)
        self.assertEqual(rounded(-65), -1)
        self.assertEqual(rounded(192), 2)
        self.assertEqual(rounded(128 * UNIT + (UNIT >> 17)), UNIT)
        self.assertEqual(rounded(128 * UNIT + (UNIT >> 17) + 1), UNIT + (UNIT >> 23))

    def test_counter(self):
        source = adapter()
        self.assertIn("self.zero += usize::from", source)
        self.assertIn("model.prediction((root, 0))", source)
        self.assertIn("cached == online", source)
        self.assertEqual((len(JOBS), len(SEARCH)), (68, 62))

    def test_selection(self):
        row = score([4, 2, 0], 32, (1, 1, 0, 1, [0, 1, 0]))
        rows = {code: [row] for code in JOBS.values()}
        rows["AN"] = [row._replace(chosen=4)]
        controls, _ = select(rows)
        self.assertEqual(controls[128, "both", "C"], "Z")
        rows["N32.M4"] = [row._replace(chosen=4)]
        controls, _ = select(rows)
        self.assertEqual(controls[128, "both", "C"], "N32.M4")
        self.assertEqual(controls[128, "N", "S"], "N128.T16")
        self.assertEqual(cell("N", 128, "F8"), "L128.F8")

    def test_centering_and_ties(self):
        q = list(range(32))
        self.assertEqual(errors(q, [x + 1 for x in q]), (1, 1, 0, 0, 496, 496))
        self.assertEqual(errors(q, [0] * 32)[3:], (1, 248, 496))
        self.assertEqual(errors(q, [31 - x for x in q])[4:], (0, 496))

    def test_boundaries(self):
        mean, tail, down = blocks([-5, 1, 2, -1] + [0] * 28 + [1] * 32)
        self.assertEqual((mean, tail, down), ([-3 / 32, 1], [3, 0], 1))
        loss = interval([0] * 48, 1)
        self.assertEqual(
            gate(1, (0.125, 0.001, 0.5, 0.1, 0.1, 0.15), loss, False), (1, 1)
        )
        self.assertEqual(
            gate(1, (0.125, 0.001, 0.5, 0.1, 0.1, 0.15), loss, True), (1, 1)
        )
        self.assertEqual(gate(1, (0.125, 0.001, 0.5, 0.1, 0, 0.25), loss, True), (0, 1))
        safe = (1, 0, 2, 0.1, 2, 0)
        good = (-0.1, -0.125, -0.05, 0.01, -0.125, -0.075)
        self.assertEqual(gate(2, good, safe, True), (1, 1))
        self.assertEqual(gate(4, good, safe, True), (0, 1))
        self.assertEqual(gate(3, good, (1, 0, 2.001, 0.1, 2, 0), True), (1, 0))

    def test_student(self):
        def integral(angle):
            value = angle
            for i in range(2, 127, 2):
                value = (
                    (i - 1) * value + math.sin(angle) * math.cos(angle) ** (i - 1)
                ) / i
            return value

        theta = math.atan(CRITICAL / math.sqrt(127))
        self.assertAlmostEqual(
            integral(theta) / integral(math.pi / 2), 1 - 0.05 / 10, places=12
        )

    def test_accounting(self):
        panel = Panel()
        row = score([1, 2], 32, (0, 10, 3, 1, [32, 0]), internal=33)
        panel.rows["N32.T4"] = [row]
        panel.sinks["N32.T4"] = 6
        self.assertEqual(
            method_work(panel, "N32.T4"), (32, 32, 29, 3, 3, 33, 0, 33, 33, 27, 27, 10)
        )
        with self.assertRaisesRegex(ValueError, "column count"):
            text([["a", "b"], ["a"]])

    def test_terminal(self):
        game = type("Game", (), {"width": 32, "end": 8192})
        self.assertEqual(Neural(game, [0] * 8193).values[-1], 0)
        with self.assertRaises(AssertionError):
            Neural(game, [0] * 8192 + [1])


if __name__ == "__main__":
    unittest.main()
