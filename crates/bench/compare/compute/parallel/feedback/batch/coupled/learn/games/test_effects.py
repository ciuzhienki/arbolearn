"""Audit order, margins, game identity, and independent seed aggregation."""
# usage: python3 -BS test_effects.py

import math
import unittest

from effects import (
    GAMES,
    POSITIONS,
    analysis,
    margin,
    median_interval,
    pairs,
    risk,
    summarize,
    verdict,
)

LOCK = ["Mean4", "Jack4", "Ridge", "Direct4"]


def scores(offset):
    return {
        (s, g, k, t): (
            offset + g * 1e-3 + k * 1e-4 + s * 1e-5 + t * 1e-6,
            0.01,
            0.75 - offset,
            2 * offset,
            17 + int(offset > 0.02),
            1,
            0,
        )
        for s in range(8)
        for g, k, t in POSITIONS
    }


class Tests(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(margin(0, 1e-6, False), 0)
        self.assertGreater(margin(0, 1.1e-6, False), 0)
        self.assertLess(margin(0.981, 1, False), 0)
        self.assertGreater(margin(0.979, 1, False), 0)
        self.assertGreater(margin(1.01, 1, True), 0)
        self.assertLess(margin(1.010001, 1, True), 0)

    def test_order_statistics_and_family_risk(self):
        self.assertEqual(median_interval(list(reversed(range(1, 129)))), (47, 64.5, 82))
        self.assertLess(risk(), 0.045)
        self.assertGreater(risk() + 48 * math.comb(128, 47) / 2**128, 0.05)
        with self.assertRaises(ValueError):
            median_interval([0.0] * 127)

    def test_position_balance(self):
        data = scores(0.01)
        summary, games, _ = summarize(data, range(8))
        self.assertEqual(len(games), len(GAMES))
        self.assertAlmostEqual(
            summary["kl"], 0.01 + 0.0035 + 0.00075 + 0.000035 + 0.000001
        )
        self.assertAlmostEqual(summary["seeds"][7] - summary["seeds"][0], 7e-5)
        self.assertAlmostEqual(
            games[6, 2][0], 0.01 + 0.006 + 0.0002 + 0.000035 + 0.000001
        )
        with self.assertRaises(ValueError):
            summarize(data, [0] * 8)
        data[0, 8, 0, 0] = data.pop((0, 7, 0, 0))
        with self.assertRaises(ValueError):
            summarize(data, range(8))

    def test_direction_overlap_and_repetition(self):
        good = scores(0.01)
        bad = scores(0.04)
        table = {m: bad for pair in pairs(LOCK).values() for m in pair}
        table["Mean4"] = good
        table["Ridge"] = scores(0.0)
        keep = {p for p in POSITIONS if p[:2] != (0, 0)}
        report, _ = analysis(table, LOCK, range(8), keep)
        a = report["contrasts"]
        self.assertEqual(len(a), 6)
        self.assertEqual(a["prior"]["kept_games"], 127)
        self.assertAlmostEqual(a["shared"]["mean"], 0.03)
        self.assertAlmostEqual(a["shared"]["worst"], -0.03)
        self.assertAlmostEqual(a["shared"]["tail"], -0.03)
        self.assertAlmostEqual(a["shared"]["mover"], 0.03)
        self.assertAlmostEqual(a["shared"]["regret"], 0.06)
        self.assertEqual(a["shared"]["different"], 1.0)
        self.assertEqual(a["charged"]["severe"], 128)
        b = {k: v.copy() for k, v in a.items()}
        b["prior"]["low"] = 0.0
        b["shared"]["severe"] = 13
        status = verdict(a, b)
        self.assertFalse(status["prior"]["positive"])
        self.assertFalse(status["charged"]["positive"])
        self.assertTrue(status["shared"]["positive"])
        self.assertFalse(status["shared"]["risk_pass"])
        b["shared"]["severe"] = 12
        self.assertTrue(verdict(a, b)["shared"]["risk_pass"])
        b["five"]["left"] = "Mean3"
        with self.assertRaises(ValueError):
            verdict(a, b)


if __name__ == "__main__":
    unittest.main()
