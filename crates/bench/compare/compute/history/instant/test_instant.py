"""Synthetic, archive-free controls for the immediate training experiment."""

import unittest

import signals
import targets as t


class Immediate(unittest.TestCase):
    def test_candidates(self):
        means = [0.0] * 163
        self.assertEqual(len(set(t.GRID)), 160)
        self.assertEqual(len(set(t.FIXED)), 20)
        means[16 * 5 + 4] = 0.2
        means[16 * 7 + 2] = 0.8
        means[16 * 2] = 0.8 + 1e-11
        means[-1] = 0.1
        selected, p = t.pick(means)
        self.assertEqual(p, 2)
        self.assertEqual(selected[6:], [(5, 4), (2, 0)])
        self.assertEqual(selected[:2], [(0, 0), (2, 0)])
        self.assertEqual(len(t.PAIRS), 16)

    def test_cross_objective_guard(self):
        means = [0.0] * 163
        means[16 * 5] = 1.0
        fixed = {(task, n): t.pick(means) for task in t.TASKS for n in t.BUDGETS}
        states = [0.9005] * 32
        states[26] = states[23] = 0.8998
        states[27] = 0.8999
        states[25] = 0.8000
        scores = {k: [states] * 128 for k in fixed}

        def tuned():
            return int(t.screen(scores, fixed)[0].splitlines()[1].split()[3])

        self.assertEqual(tuned(), 0)
        states[22] = 0.9
        self.assertEqual(tuned(), 1)
        fixed["recovery", 672] = t.pick([0.0] * 163)
        self.assertEqual(tuned(), 0)

    def test_margin_and_tails(self):
        self.assertEqual(t.passes([-0.0005] * 128, -0.0005), (0, 1))
        self.assertEqual(t.passes([0.002] * 127 + [-0.025], 0.0005), (1, 1))
        self.assertEqual(t.passes([0.002] * 126 + [-0.025] * 2, 0.0005), (1, 0))

    def test_next_slope(self):
        data = {"visible": [0] * 30, "outcomes": [2**30 - 1]}
        q = [0.0] * 90
        self.assertEqual(signals.clipped("recovery", data, 0, q, q), 0)
        q[3 * 5] = -0.001
        self.assertEqual(signals.clipped("recovery", data, 0, q, q), 1 << 5)


if __name__ == "__main__":
    unittest.main()
