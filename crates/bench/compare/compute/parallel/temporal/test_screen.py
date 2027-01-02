"""Accounting and decisions on synthetic entries only."""

import unittest

import screen
import solver
from scoring import Accuracy, Variation, accuracy, cost

GOOD = Accuracy(0.0, 0.0, 0.0, 1e-4, 1e-5, 0.0, 0, 1, 0, 0, 0.0)


class Limits(unittest.TestCase):
    def test_each_scan_and_final_join_is_paid(self):
        # Eight leaves, two lower levels (4+2 pairs) and three levels of applications.
        self.assertEqual(tuple(cost(8, "Newton", 2)), (24, 32, 18, 21, 13, 7, 21))
        self.assertEqual(tuple(cost(8, "Jacobi", 2)), (24, 0, 6, 7, 13, 7, 11))
        self.assertEqual(cost(8, "Posterior", 2).units(), 83)
        for h in (512, 2048):
            self.assertLess(cost(h, "Newton", 4).units(), 24 * h)
            self.assertGreater(cost(h, "Newton", 8).units(), 24 * h)
            self.assertEqual(cost(h, "Serial", 0).units(), h)
            self.assertEqual(cost(h, "Jacobi", h - 1).paired_solves, h * h)

    def test_readout_thresholds(self):
        self.assertTrue(GOOD.qualifies())
        for change in (
            {"value_bound": 0.0001001},
            {"probability_bound": 0.0000101},
            {"disagreements": 1},
        ):
            self.assertFalse(GOOD._replace(**change).qualifies())

    def test_static_tie_does_not_hide_a_changed_sign(self):
        rows = solver.model("Wait", 1)
        truth = [((0.0, 0.5, 0.0), (0.0, 0.5, 0.01))]
        report = solver.Report(
            [((0.0, 0.5, 0.0), (0.0, 0.5, -0.01))], [((0.0, 0.0), (0.0, 0.02))], 0.0
        )
        x = accuracy(rows, report, truth)
        self.assertEqual((x.structural_ties, x.uncertain, x.disagreements), (1, 1, 1))
        self.assertEqual(x.worst_regret, 0.01)
        report.bounds[0] = ((0.0, 0.0), (0.0, 0.019))
        with self.assertRaises(ArithmeticError):
            accuracy(rows, report, truth)

    def test_terminal_scan_cannot_be_omitted(self):
        rows = solver.model("Switch", 8)
        result, guess = solver.induction(rows, 0.25)
        trial = dict(solver.snapshots(rows, 0.25, "Jacobi", [7]))[7]
        audit = solver.readout(rows, solver.solve_rows(rows, guess, 0.25), guess, 0.25)
        self.assertEqual(audit, trial)
        self.assertTrue(accuracy(rows, trial, result).qualifies())

    def test_gate_uses_independent_controls(self):
        def trial(f, h, l, m, k, x):
            ok = (
                m == "Newton"
                and k >= 4
                or m == "Serial"
                or m == "Jacobi"
                and k == h - 1
            )
            score = GOOD if ok else GOOD._replace(disagreements=1)
            return screen.Entry(
                f, h, l, m, k, x, Variation(1, 0.1), score, cost(h, m, k)
            )

        entries = [
            trial(f, h, l, m, k, x)
            for f, h, l in screen.conditions()
            for m, ks, x in [
                ("Serial", (0,), 0),
                ("Jacobi", (h - 1,), 0),
                *screen.schedules(h, f),
            ]
            for k in ks
        ]
        for missing in (entries[:-1], entries + [entries[-1]]):
            with self.assertRaises(ValueError):
                screen.passed_index(missing)
        z = screen.passed_index(entries)
        self.assertEqual(len(list(screen.conditions())), 64)
        self.assertEqual(list(screen.gates(z))[-2], (4, 6, 4, 3, 1, 3, 1))
        for m, k in [("Posterior", 4), ("Jacobi", 3), ("Midpoint", 2)]:
            control = z.copy()
            for l in screen.RATES:
                key = "Switch", 512, l, m, k, 0
                control[key] = z[key]._replace(score=GOOD)
            self.assertEqual(list(screen.gates(control))[-2][-2:], (0, 0))
        self.assertEqual(list(screen.gates(z))[-1][-2:], (0, 0))


if __name__ == "__main__":
    unittest.main()
