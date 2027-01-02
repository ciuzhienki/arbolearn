"""Tiny fixtures for replay planning and the joint variation screen."""

import unittest
from unittest.mock import patch

import screen


class ScreenTests(unittest.TestCase):
    def test_calibration_uses_only_sampled_outcomes(self):
        with self.assertRaisesRegex(ValueError, "source"):
            screen.simulate("service", 1, 3)
        with patch.object(
            screen.data, "draw", side_effect=lambda seed, j: (j // 90) % 2
        ):
            for task in ("dispatch", "reserve"):
                table = screen.simulate(task, 1, 2)
                for i, (r, observed) in enumerate(table):
                    state, action = divmod(i, 3)
                    t = state // 2 % 3
                    p, expected = screen.oracle.law(task, state, action)
                    gain = 1 + 0.15 * t if task == "dispatch" else 0.25 + 0.25 * t
                    self.assertAlmostEqual(r, expected + (0.5 - p) * gain)
                    self.assertEqual(observed, 0.5 if t < 2 else 0.0)

    def test_uses_fixed_preference_before_candidate_order(self):
        self.assertEqual(screen.choose((0.0, 1.0, 1.0 - 0.5e-10), 2), 2)
        self.assertEqual(screen.choose((0.0, 1.0 - 0.5e-10, 1.0), 0), 1)

    def test_empirical_optimal_values_and_midpoints(self):
        table = [((s // 6 + a) * 0.01, 0.5) for s in range(30) for a in range(3)]
        table[0] = (0.1, 1.0)
        table[3 * 3] = (0.4, 0.0)
        value, q = screen.solve(table)
        self.assertAlmostEqual(q[0], 0.1 + 0.95 * (0.4 + 0.95 * 0.02))
        self.assertGreater(value, screen.solve(table, bytes(30))[0])
        self.assertEqual(len(screen.interpolate(q)), 72)
        self.assertAlmostEqual(screen.interpolate(q)[0], (q[0] + q[18]) / 2.0)

    def test_no_information_stops_all_cells(self):
        fits = [(2, (0.0, 0.0, 1.0))] * 64
        self.assertEqual(screen.count(fits, 1), (32, 0))
        fits = [(2, (0.0, 0.0, 0.0005))] * 64
        self.assertEqual(screen.count(fits, 1), (0, 0))
        fits[:2] = [(0, (1.0, 0.0, 0.0)), (1, (0.0, 1.0, 0.0))]
        self.assertEqual(screen.count(fits, 1), (1, 1))
        self.assertFalse(screen.passes([(6, 6)] * 3 + [(32, 5)]))
        self.assertTrue(screen.passes([(6, 6)] * 4))


if __name__ == "__main__":
    unittest.main()
