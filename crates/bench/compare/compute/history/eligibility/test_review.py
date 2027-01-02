# usage: python3 -BS test_review.py
"""Offline numerical and bookkeeping fixtures. No records or training required."""

import math
import struct
import tempfile
import unittest
from pathlib import Path

from audit import Fit, Segment, check, choose, replay
from design import ARMS, PANELS, RATES, STOPS, case
from law import optimum, outcomes, score, value
from report import compare, costs, differences, estimate, qualifies, storage
from review import inspect


def fictitious():
    for phase, n in PANELS.items():
        fits = []
        for t in (0, 1):
            for i in range(1, n + 1):
                for a, arm in enumerate(ARMS):
                    for k in range(len(RATES[a])):
                        views = {}
                        for j, stop in enumerate(STOPS):
                            x = 0.05 + 0.01 * a + 0.05 * (k == 2)
                            if arm == "A":
                                x += i * 0.001 + j * 0.001
                            profile = (x, 0.0, 0.0, 0.0, 0.0, 0.0)
                            views[stop] = Segment(
                                (20, 1, 1, 1, 1),
                                {
                                    "cents": 1,
                                    "updates": stop - 3072 * j,
                                    "interactions": stop - 3072 * j,
                                    "live": 1,
                                    "current_heads": 1,
                                    "next_heads": 1,
                                },
                                {"L": profile, "U": profile},
                            )
                        fits.append(Fit(t, i, arm, k, 1, views))
        yield phase, fits


class TestScreen(unittest.TestCase):
    def test_exact_random_and_optimal_policies(self):
        for task, expected in enumerate((0.52966979467, 61.9396993306)):
            v, q, amount = optimum(task)
            self.assertAlmostEqual(amount, expected, places=8)
            c = case(task, 1, b"fixture", None)
            raw = [q[s][a] for s, menu in enumerate(c.menu) for a in menu]
            _, loss, _, regret, hit, gap = score(c, raw)
            self.assertLess(max(abs(loss), abs(regret), gap), 1e-10)
            self.assertEqual(hit, 1)
            # Integrate once by drawing all possible tickets under uniform play.
            obj = value(task, None)
            for s, menu in enumerate(outcomes(task)):
                if menu:
                    total = sum(
                        r / 100 + 0.99 * obj[y] for events in menu for y, r in events
                    )
                    self.assertAlmostEqual(
                        total / len(menu) / len(menu[0]), obj[s], places=10
                    )
            self.assertGreater(max(v), 0)

    def test_non_greedy_update_after_a_greedy_draw(self):
        c = case(0, 1, b"test", None)
        c.menu[0] = [0, 1, 2, 3]
        c.menu[1] = [0, 1, 2, 3]
        c.events = bytes([2, 1, 1, 1])
        old = (0, False, [0] * 16)
        _, counts = replay(c, "A", bytes([2 + 8 * 2, 1 + 8 * 3]), 0, old, 0, 0, 0)
        self.assertEqual(
            (counts["uniform"], counts["nongreedy"], counts["prior"], counts["resets"]),
            (2, 1, 1, 1),
        )
        with self.assertRaisesRegex(ValueError, "impossible"):
            replay(c, "A", bytes([1]), 0, old, 0, 0, 0)

    def test_incomplete_observations_are_failures(self):
        c = case(0, 1, b"fixture", None)
        c.jobs = [(0, 1)]
        raw = struct.pack("<4BQBBHi5Q", 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0)
        fits, _ = check([c], raw)
        self.assertEqual(fits[0].failed_at, 1)
        for bad in (raw + b"x", raw[:-12], raw[:12] + bytes([0]) + raw[13:]):
            with self.assertRaises(ValueError):
                check([c], bad)
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            inspect(Path(folder))

    def test_selection_is_costed_and_numerical_failure_cannot_win(self):
        panels = dict(fictitious())
        fits = panels["develop"]
        selected, invalid, *_ = choose(fits)
        self.assertFalse(invalid)
        self.assertEqual(selected[0]["H*"], ("H100", 2, "L"))
        failed = next(f for f in fits if (f.task, f.arm, f.rate) == (0, "H100", 2))
        failed.error = 1
        selected, _, *_ = choose(fits)
        self.assertEqual(selected[0]["H*"], ("H1", 2, "L"))
        summary = compare(panels) | costs(panels)
        self.assertEqual(len(summary["paired"].splitlines()), 59)
        self.assertEqual(len(summary["gate"].splitlines()), 3)
        required = next(
            f for f in panels["screen"] if (f.task, f.arm, f.rate) == (0, "A", 2)
        )
        required.error = 1
        row = compare(panels)["gate"].splitlines()[1].split("\t")
        self.assertEqual(row[-3], "0")
        self.assertAlmostEqual(float(row[2]), optimum(0)[0][0], places=8)
        required.error = 0
        for f in fits:
            if f.task == 0 and f.arm == "Q" and f.index == 1:
                f.error = 1
        summary = compare(panels)
        self.assertNotIn("Lake\tA\tQ\t", summary["paired"])
        self.assertNotIn("Q", summary["gate"].splitlines()[1].split("\t")[-1])

    def test_thresholds_include_both_stops_and_the_risk_boundary(self):
        changes = [0.05, 0.055] * 32
        self.assertTrue(
            qualifies((changes, changes), [1.0, 1.0, 1.0], 1.0, True)[2][-1]
        )
        row = [-0.05] * 4 + changes[4:]
        self.assertTrue(qualifies((row, changes), [1.0, 1.0, 1.0], 1.0, True)[2][-1])
        row[:4] = [-0.05001] * 4
        self.assertFalse(qualifies((row, changes), [1.0, 1.0, 1.0], 1.0, True)[2][-1])
        self.assertFalse(
            qualifies(([1.0] * 64, [1.0] * 64), [1.0] * 3, 1.0, True)[2][-1]
        )
        self.assertEqual(differences([1e-10, 1.0], [0.0, 2.0]), [0.0, -1.0])
        self.assertAlmostEqual(estimate([1.0, -1.0] * 32)[1], 1 / math.sqrt(63.0))
        self.assertEqual(storage(0, "A", "U"), 676 * 20)
        self.assertEqual(storage(1, "H100", "L"), 613 * 16)


if __name__ == "__main__":
    unittest.main()
