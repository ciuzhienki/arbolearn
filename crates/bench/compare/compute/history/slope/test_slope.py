"""Small offline checks, independent of any experimental archives."""

import hashlib
import unittest

import analysis
import audit
import design
import packets
import review


def fake():
    row = packets.Row(3, [2] * 16)
    q = tuple([0.2, 0.4, 0.6] * 54)
    row.planner = dict.fromkeys(design.STOPS, q)
    row.labels = [[(0.4, 0.5)] * 3] * 30
    for code in range(19):
        for read in "LM" if code < 18 else "L":
            for date in range(12, 193, 12):
                row.values[code, date, read] = q
                row.inference[code, date, read] = 5
        row.clocks[code] = (7, [8 if code else 18] * 16, [3] * 16)
        if code in (0, 1, 18):
            row.report[code] = [(0.5, 1.0, 0.25, 2.0, 0)] * 192
    return row


class Slope(unittest.TestCase):
    def test_a_nan_or_a_small_wrong_curvature_can_never_pass(self):
        for bad in [float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                audit.gap(0.0, bad)
            with self.assertRaises(ValueError):
                audit.gap(bad, 0.0, True)
        self.assertEqual(audit.gap(2e-10, 1e-10, True), 1.0)
        with self.assertRaises(ValueError):
            audit.gap(1e-300, 0.0, True)

    def test_only_both_controls_on_both_tasks_advance(self):
        primary = [
            (task, k, int((task, k) != ("reserve", "A")))
            for task in design.TASKS
            for k in ("U", "A", "P")
        ]
        tables = {"screen": [(), *primary], "decision": []}
        analysis.decide(design.TASKS, tables)
        self.assertEqual(tables["decision"][-1], ("both", 4, 3, 0))

    def test_overlapping_severe_stops_count_once(self):
        d = [-0.025, -0.025] + [0.01] * 22
        self.assertEqual(analysis.gate(d, d)[5:7], (2, 2))
        self.assertEqual(analysis.gate(d, d)[-1], 1)
        self.assertEqual(analysis.gate(d, d[1:] + d[:1])[-1], 0)
        self.assertEqual(analysis.gate([-0.0006] * 24, [0.002] * 24)[-1], 0)

    def test_tuning_and_timing_do_not_look_at_screen_returns(self):
        tables = {k: [v.split()] for k, v in design.TABLES.items()}
        rows = [fake(), fake()]
        picks, fraction, windows = analysis.calibrate("reserve", rows, tables, {})
        self.assertEqual((picks["A"], picks["huber"]), ((2, "L"), (10, "L")))
        self.assertEqual(fraction, 0.5)
        self.assertEqual(windows[48], {"S": 24, "U": 48, "A": 48})
        self.assertEqual(windows[192]["S"], 96)
        analysis.signals("screen", "reserve", rows, tables)
        analysis.aggregate("reserve", rows, picks, windows, tables)
        for items in tables.values():
            review.render(items)
        self.assertTrue(all(r[-1] == 0 for r in tables["screen"][1:]))

    def test_delayed_target_can_disagree_with_the_online_maximum(self):
        q = [[2.0, 7.0, 1.0]] * 30
        cached = [[10.0, -2.0, 7.0]] * 30
        y = audit.targets([[(0.0, 1)] * 90] * 2, q, cached)
        self.assertEqual([y[0][i] for i in (0, 11, 12)], [-1.9, -1.9, 0.0])

    def test_directional_derivative_matches_a_centered_difference(self):
        m = audit.initialize(33)
        g = audit.initialize(42)
        h, _ = audit.predict(m, 15)
        y = audit.derivative(m, 15, h, g)
        step = 1e-6
        after, before = (
            audit.predict([a + v * b for a, b in zip(m, g)], 15)[1]
            for v in (step, -step)
        )
        for x, z, d in zip(after, before, y):
            self.assertAlmostEqual((x - z) / (2 * step), d, 8)

    def test_empirical_solver_and_scorer_agree_on_true_law(self):
        q = fake().values[0, 48, "L"]
        data = []
        for row in range(30):
            data.append([])
            for a in range(3):
                p, r = design.oracle.law("reserve", row, a)
                data[-1].append((r, p))
        actual, _ = design.solve(data, q)
        other = design.oracle.score(q, design.oracle.table("reserve", "seeds"))
        self.assertAlmostEqual(actual, other.value, 13)

    def test_seed_intervals_and_truncated_packet(self):
        self.assertEqual(len(design.opening()), 4)
        with self.assertRaises(ValueError):
            packets.read(iter([["H", 0, 1, 2]]), [0], [48], 1.0, hashlib.sha256())


if __name__ == "__main__":
    unittest.main()
