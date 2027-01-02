"""Counterexamples to first-step safety and fall-count approximations."""

import csv
import lzma
import unittest

from calibration import Totals
from evaluate import average, forward, values
from evidence import HERE, LIVE, hazard, outcomes, parse, risk
from slippery.adaptive.review import close


class Risk(unittest.TestCase):
    def test_empty_calibration_stratum_has_no_score(self):
        totals = Totals()
        self.assertEqual(totals.result(), (0, 0, "", "", "", ""))
        totals.add(1, 0, 0.25)
        n, risky, p, actual, error, raw = totals.result()
        self.assertEqual((n, risky, p, actual, raw), (1, 1, 1 / 9, 0.25, 0.25))
        self.assertAlmostEqual(error, 0.25 - 1 / 9)

    def test_probability_of_a_later_fall(self):
        self.assertGreater(risk(14, 0), 0)
        self.assertLess(risk(70, 0), risk(14, 0))
        self.assertAlmostEqual(risk(3, 1), 0.4)
        self.assertAlmostEqual(sum(outcomes(24, 4).values()), 1.0)
        self.assertAlmostEqual(outcomes(24, 4)[36, 2, True], 1 / 9)
        self.assertGreater(hazard(24, 4), 1 / 9)
        self.assertEqual(hazard(24, 2), 0.0)
        commands = [0] * 37
        commands[24] = 4
        commands = tuple(commands)
        self.assertEqual(values(commands, 1)[24].catastrophe, 0.0)
        self.assertAlmostEqual(values(commands, 2)[24].catastrophe, 1 / 9)
        for horizon in (2, 7, 64):
            self.assertTrue(
                close(
                    average(values(commands, horizon)), forward(commands, LIVE, horizon)
                )
            )

    def test_fall_probability_is_not_a_count(self):
        loop = values((1,) * 37)[36]
        self.assertAlmostEqual(loop.reward, -2176.0)
        self.assertAlmostEqual(loop.falls, 64 / 3)
        self.assertAlmostEqual(loop.catastrophe, 1 - (2 / 3) ** 64)
        self.assertEqual(loop.goal, 0.0)

    def test_old_regression_and_corrupt_accounting(self):
        with lzma.open(HERE / "roots-3277001.csv.xz", "rt") as src:
            records = [
                line
                for line in csv.reader(src)
                if line[1:5] == ["3277006", "36", "0", "96"]
            ]
        self.assertEqual(len(records), 4)
        full = parse(records[0])[1]
        self.assertEqual((full.original, full.veto(True)), (2, 1))
        adaptive = parse(records[3])[1]
        self.assertEqual(hazard(36, adaptive.chosen), 0.0)
        corrupt = records[3].copy()
        corrupt[6] = str(int(corrupt[6]) + 1)
        with self.assertRaisesRegex(ValueError, "calls|probe cost"):
            parse(corrupt)
        corrupt = records[3].copy()
        corrupt[10] = str((adaptive.chosen + 1) % 4)
        with self.assertRaisesRegex(ValueError, "readout"):
            parse(corrupt)


if __name__ == "__main__":
    unittest.main()
