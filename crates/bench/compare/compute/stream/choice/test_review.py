# usage: python3 -BS test_review.py
"""Small synthetic tests with no training, toolchain, or archive dependency."""

import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import costs
import empirical
import results as r
import screen
import tape
import verify
from experiment import CONTROLS, DIR, TOLERANCE
from records import BUDGETS, FIXED, TASKS


class Replay(unittest.TestCase):
    def test_pooled_successors_and_action_order(self):
        menus = [[1, 0], []]
        reward = tape.encoded(1)
        half = tape.encoded(0.5)
        stop = [1, reward, 0, 1]
        cells = [
            [[stop], [stop]],
            [[[0, reward, half, 1]], [[1, 0, 0, 1]]],
        ]
        kernels = empirical.tables(cells, menus, 2)
        for kernel, expected in zip(kernels, (2, 0, 2 / 3), strict=True):
            self.assertAlmostEqual(empirical.estimate(kernel, [1]), expected)
        self.assertEqual(empirical.greedy_table(kernels[2], menus), [0, 0])
        with self.assertRaisesRegex(ValueError, "coverage"):
            empirical.tables(cells, menus, 4)
        with self.assertRaisesRegex(ValueError, "terminal"):
            empirical.reconstruct([(1, 0, half, 1)], menus, 1)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            empirical.value(0x7F800000)

    def test_threshold_precedes_tie_breaking(self):
        left = [1, 2] + [0] * 6
        right = [2, 1] + [0] * 6
        self.assertEqual(empirical.choose([left, right], 1), (1, 0))
        self.assertEqual(empirical.choose([left, right], 7), (0, 1))
        self.assertEqual(empirical.choose([[0.9e-10, 1.1e-10] + [0] * 6], 7)[0], 1)
        self.assertEqual(empirical.choose([[1.1e-10, 2.0e-10] + [0] * 6], 7)[0], 0)

    def test_prefix_inclusion_and_physical_actions(self):
        a, b = (1, 0, 0), (2, 0, 0)

        def window(x, y):
            fold = [[*a, x], [*b, y]]
            return {"cells": [[fold, fold]]}

        short = window(300, 84)
        tape.prefixes([(a, b)], [short, window(300, 468)])
        with self.assertRaisesRegex(ValueError, "prefix"):
            tape.prefixes([(a, b)], [short, window(299, 469)])
        with self.assertRaisesRegex(ValueError, "physical"):
            tape.prefixes([(b,)], [short, window(300, 468)])
        self.assertEqual(tape.edges("inventory")[19][3][1], tape.encoded(-(2.0**-51)))

    def test_screening_needs_both_budgets_and_two_tasks(self):
        self.assertFalse(screen.qualifies({("lake", 768), ("cliff", 768)}))
        self.assertFalse(screen.qualifies({("lake", 768), ("lake", 1536)}))
        self.assertTrue(screen.qualifies({("lake", 768), ("cliff", 1536)}))
        self.assertEqual(screen.tuned_threshold([1, 1, 3], 2), (1, 1))
        self.assertEqual(screen.tuned_threshold([0], 1), (TOLERANCE, 0))

    def test_parameter_readouts_and_prefix_charges(self):
        for method in FIXED:
            self.assertAlmostEqual(sum(verify.weights(method)), 1)
        self.assertEqual(verify.weights("swa2"), [0] * 7 + [0.5] * 2)
        self.assertAlmostEqual(verify.weights("ema4")[-1], 0.25)
        rows = 247 * 1536
        self.assertEqual(costs.cardinalities(1, True), (3, 0, rows, rows, 45, 432, 48))
        self.assertEqual(costs.cardinalities(1, False), (0, 3, 0, rows, 0, 0, 0))


class Decisions(unittest.TestCase):
    def test_severe_union_then_adjacent_clusters(self):
        live = [-2, 0, -1, 0] + [0] * (r.N - 4)
        reset = [-3, -4, -1, 0] + [0] * (r.N - 4)
        out = r.risk(live, reset, 1)
        self.assertEqual((out["live_severe"], out["reset_severe"]), (1, 2))
        self.assertEqual((out["severe"], out["severe_pairs"]), (2, 1))
        self.assertAlmostEqual(r.upper(0), 1 - (0.05 / 30) ** (1 / 384))
        self.assertLess(r.upper(7), 0.05)
        self.assertGreater(r.upper(8), 0.05)

    def test_paired_panel_gate_and_tail_allocation(self):
        self.assertAlmostEqual(r.intervals.critical(r.PAIRS, r.TAIL), 3.166463524)
        self.assertEqual(int(r.intervals.BOOTSTRAP * r.TAIL), 166)
        deltas = [0.1, 0.1, 0.2, 0.2] * 192
        zeros = [0] * r.N
        for panel in ([0.1] * r.N, zeros[:384] + deltas[384:]):
            self.assertFalse(r.inference(panel, zeros, 1, (0.05, 0.18), False)["gain"])
        self.assertTrue(r.inference(deltas, zeros, 1, (0.1, 0.2), False)["passes"])
        reverse = r.inference([-v for v in deltas], zeros, 1, (-0.2, -0.1), True)
        self.assertTrue(reverse["harm"])
        self.assertEqual(reverse["fit_se"], "na")
        self.assertEqual(r.differences([-1e-10, 2e-10], [0, 0]), [0, 2e-10])

    def test_stricter_personalization_and_split_gates(self):
        scores = {
            k: {"gain": 1, "harm": 0, "passes": 1, "upper_risk": 0.01}
            for k in product(TASKS, BUDGETS, CONTROLS)
        }
        scores["lake", 768, "pooled"]["passes"] = 0
        self.assertTrue(r.gates(scores).endswith("29\t6\t5\t6\t1\n"))
        scores["cliff", 1536, "fixed"].update(passes=0, upper_risk=0.06)
        self.assertTrue(r.gates(scores).endswith("28\t5\t4\t5\t0\n"))

    def test_missing_data_fails_before_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = subprocess.run(
                [
                    sys.executable,
                    "-BS",
                    DIR / "review.py",
                    "--records",
                    Path(tmp) / "absent",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertNotEqual(output.returncode, 0)
        self.assertIn("missing choice records", output.stderr)
        self.assertEqual(output.stdout, "")


if __name__ == "__main__":
    unittest.main()
