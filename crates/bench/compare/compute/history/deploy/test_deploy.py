"""Exercise the scoring and transfer gates without training or local measurements."""

import csv
import io
import math
import tempfile
import unittest
from pathlib import Path

import comparisons as comp
import laws
import paired
import panels
from calibration import evidence


def forward(task, law, policy, reset):
    edges, live, _ = laws.oracle(task, law)
    distribution = [
        float(i == laws.START[task]) if reset else float(i in live) / len(live)
        for i in range(len(edges))
    ]
    value = 0.0
    for _ in range(256):
        updated = [0.0] * len(edges)
        for s, a in zip(live, policy, strict=True):
            for p, target, reward in edges[s][a]:
                value += distribution[s] * p * reward
                updated[target] += distribution[s] * p * 0.95
        distribution = updated
    return value


class Transfer(unittest.TestCase):
    def test_weighted_branches_hold_geometry_fixed(self):
        for task in laws.TASKS:
            edges, live, truth = evidence.audit.oracle(task)
            original = laws.oracle(task, "old")
            self.assertEqual(original, (edges, live, [truth[i] for i in live]))
            for law in laws.SHIFTS:
                changed, states, _ = laws.oracle(task, law)
                self.assertEqual(states, live)
                for before, after in zip(edges, changed, strict=True):
                    for a, b in zip(before, after, strict=True):
                        self.assertEqual([e[1:] for e in a], [e[1:] for e in b])
                        self.assertAlmostEqual(sum(e[0] for e in b), 1.0)
                        self.assertNotEqual(a, b)

    def test_returns_match_forward_propagation(self):
        for task in laws.TASKS:
            policy = bytes(map(min, laws.optimal(task, "old")))
            for law in laws.LAWS[task]:
                actual = laws.returns(task, law, policy)
                for reset in (False, True):
                    self.assertAlmostEqual(
                        actual[reset], forward(task, law, policy, reset), places=10
                    )

    def test_a_gain_does_not_imply_an_interaction(self):
        base = [0.0] * 512
        improved = [0.01, 0.02] * 256
        self.assertEqual(comp.compare(improved, improved, base, 0.05)[-2:], (1, 0))
        self.assertEqual(comp.compare(base, improved, base, 0.05)[-2:], (1, 1))
        self.assertEqual(comp.compare(base, improved, [-0.06] * 512, 0.05)[-2:], (0, 0))
        self.assertEqual(comp.compare(base, [0.01] * 512, base, 0.05)[-2:], (0, 0))
        self.assertEqual(comp.compare(base, base, base, 0.05)[-2:], (0, 0))

    def test_exact_tail_and_panel_offsets(self):
        self.assertEqual(comp.TESTS, 80)
        self.assertAlmostEqual(comp.risk_upper(0), 1 - (0.05 / 80) ** (1 / 512))
        self.assertLess(comp.risk_upper(10), 0.05)
        self.assertGreater(comp.risk_upper(11), 0.05)
        self.assertEqual(
            comp.worst([0.0] * 256 + [-2.0] + [-1.0] * 255), (-2.0, "b", 1)
        )
        self.assertAlmostEqual(comp.CRITICAL, 3.7356357519, places=8)
        with self.assertRaisesRegex(ValueError, "invalid"):
            comp.estimate([math.nan] * 512)

    def test_score_all_arms_and_keep_aliases(self):
        values = [laws.Outcome(1.0, 0.0, 0.0, 1.0, 0.5, 1.0)] * 512
        groups = {
            (task, end, law, arm): values
            for task in paired.TASKS
            for end in paired.BUDGETS
            for law in laws.LAWS[task]
            for arm in paired.ARMS
        }
        result = comp.report(groups)
        rows = list(csv.DictReader(io.StringIO(result["summary.tsv"]), delimiter="\t"))
        self.assertEqual(len(rows), 80)
        self.assertTrue(all(r["ties"] == "512" and r["passed"] == "0" for r in rows))
        self.assertEqual(paired.recipes()["lake", 768]["Fixed"], "ema4/1")
        self.assertEqual(paired.recipes()["inventory", 768]["Single"], "read8/1")

    def test_changed_seeds_and_missing_measurements_fail(self):
        self.assertEqual([len(g) for g in paired.verify_seeds().values()], [256, 256])
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with self.assertRaisesRegex(ValueError, "file list"):
                paired.inventory(folder, False)
            path = folder / "seeds.tsv"
            path.write_text("a\t1\t2\t256\n")
            with self.assertRaisesRegex(ValueError, "seed commitment"):
                panels.seeds(path)


if __name__ == "__main__":
    unittest.main()
