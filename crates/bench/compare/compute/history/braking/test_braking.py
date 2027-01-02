"""Small arithmetic and gate tests. Run without a dataset or a compiler."""

import itertools
import unittest

import audit
import design as d
import review


def panel():
    rows = []
    for _ in range(d.N):
        keys = list(itertools.product(d.ARMS, range(4), d.READS))
        jobs = list(itertools.product(d.ARMS, range(4)))
        scores = {
            (key, cell, target): {"return": 0.9, "steps": 1}
            for key in keys
            for cell in d.CELLS
            for target in d.TARGETS
        }
        rows.append(
            {
                "cost": dict.fromkeys(keys, 100),
                "free": dict.fromkeys(keys, 95),
                "scores": scores,
                "spec": dict.fromkeys(jobs, (5, 5, 5, 5, 10, 0.5)),
                "inputs": [4096, 1234, 100, 100, 100, 100],
                "failed": {},
                "steps": 600,
                "runtime": [100, 80, 1, 1500],
                "calls": dict.fromkeys(
                    itertools.product(jobs, d.CELLS, d.READS), (3, 1)
                ),
            }
        )
    return rows


class TestBraking(unittest.TestCase):
    def test_witness(self):
        for start in audit.grid():
            self.assertTrue(audit.protected(start))
            for price in (0.0, 0.2):
                candidates = []
                for a, b in itertools.product(range(3), repeat=2):
                    middle, r, stop, escape = audit.step(start, a)
                    self.assertFalse(escape)
                    r -= price * (a != 1)
                    if not stop:
                        _, q, stop, escape = audit.step(middle, b)
                        r += 0.95 * (q - price * (b != 1))
                    if stop:
                        candidates.append((r, a))
                v, action = max(candidates)
                oracle, bound = audit.optimum(start, price)
                self.assertEqual(oracle, action)
                self.assertAlmostEqual(v, bound, 14)
                self.assertGreater(v, 1.0669 - 0.95 * price)

    def test_policy_and_trajectory(self):
        w = [0.0] * 195
        self.assertEqual(audit.greedy(w, (0.5, 0.0)), 0)
        w[0] = 1.0
        w[160] = 2.0
        self.assertEqual(audit.greedy(w, (0.5, 0.0)), 2)
        self.assertEqual(audit.greedy(w, (-0.5, 0.0)), 0)
        starts = [(0.095, -0.17)] * 160
        bits = "00000000" * 193 + "3f800000" + "00000000"
        grid, probe, count = audit.score(
            starts, True, ",".join(["11"] * 160), bits, True
        )
        self.assertAlmostEqual(grid["return"], 1.03365625)
        self.assertEqual(probe["hit"], 1)
        self.assertAlmostEqual(probe["regret"], 0)
        self.assertEqual(count, 320)
        with self.assertRaisesRegex(ValueError, "greedy"):
            audit.score(starts, True, "2", bits, True)
        with self.assertRaisesRegex(ValueError, "trajectory end"):
            audit.score(starts, True, "1", bits, True)

    def test_groups_and_ties(self):
        self.assertEqual(len(d.trials(None, 5)), 28)
        seen = set()
        roots = list(d.roles(bytes(32), d.PHASES[0], seen))
        self.assertEqual(len(seen), 56)
        self.assertTrue(all(252 <= s[0] <= 335 and 504 <= s[1] <= 671 for s in roots))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            list(d.roles(bytes(32), d.PHASES[0], seen))
        runs = panel()
        for r in runs:
            for cell in d.CELLS:
                r["scores"][("SGD", 1, "L"), cell, "ordinary"]["return"] += 1e-11
        selected = d.selection(runs)
        self.assertEqual(selected["SGD"], ("SGD", 0, "L"))
        self.assertEqual(selected["Average"], ("H1", 0, "M"))
        reduced = d.trials(selected, 5)
        self.assertIn("H1:0:LME", reduced)
        self.assertEqual(len(reduced), 7)
        tables = review.tables(
            {d.PHASES[0]: (runs, selected, d.gate(runs, selected, d.PHASES[0]))}
        )
        self.assertEqual(len(tables["paired"].lines), 43)
        del runs[0]["cost"][selected["SGD"]]
        self.assertEqual(d.gate(runs, selected, d.PHASES[1])["status"], "stop")

    def test_fixed_validation_pool(self):
        for duplicate in (True, False):
            runs = panel()
            selected = d.selection(runs)
            if not duplicate:
                selected["Average"] = ("H1", 1, "M")
            frozen = {key[:2] for key in selected.values()}
            for r in runs:
                r["cost"] = {
                    key: v for key, v in r["cost"].items() if key[:2] in frozen
                }
            self.assertEqual(len(d.trials(selected, 42)), len(frozen))
            self.assertEqual(
                d.gate(runs, selected, d.PHASES[1])["controls"], 18 if duplicate else 21
            )

    def test_unselected_cheap_average(self):
        runs = panel()
        cheap = ("SGD", 0, "M")
        for r in runs:
            for key, val, ns in (
                (("Y", 0, "M"), 0.995, 85),
                (("H100", 0, "M"), 1.0, 100),
                (cheap, 0.995, 60),
            ):
                for c in d.CELLS:
                    r["scores"][key, c, "ordinary"]["return"] = val
                r["cost"][key] = r["free"][key] = ns
        chosen = d.selection(runs)
        self.assertNotIn(cheap, chosen.values())
        gate = d.gate(runs, chosen, d.PHASES[0])
        self.assertEqual(gate["controls"], 72)
        self.assertEqual(gate["status"], "stop")
        self.assertAlmostEqual(gate["free_ratio"], 85 / 60)
        for r in runs:
            r["cost"][cheap] = r["free"][cheap] = 100
        self.assertEqual(d.gate(runs, chosen, d.PHASES[0])["status"], "pass")

    def test_dominated_cost(self):
        runs = panel()
        chosen = d.selection(runs)
        y = chosen["Y"]
        for r in runs:
            for label, value, cost in (
                ("Y", 0.976, 85),
                ("SGD", 0.985, 60),
                ("H100", 1.0, 100),
            ):
                arm = chosen[label]
                r["cost"][arm] = r["free"][arm] = cost
                for c in d.CELLS:
                    r["scores"][arm, c, "ordinary"]["return"] = value
        self.assertEqual(d.gate(runs, chosen, d.PHASES[0])["status"], "stop")
        for r in runs:
            for c in d.CELLS:
                r["scores"][y, c, "ordinary"]["return"] = 0.994
            r["cost"][y] = 51
            r["scores"][y, "shift", "protected"]["return"] = 0.7
        self.assertEqual(d.gate(runs, chosen, d.PHASES[0])["status"], "pass")
        self.assertEqual(d.gate(runs, chosen, d.PHASES[1])["status"], "stop")
        for r in runs:
            r["cost"][chosen["SGD"]] = 120
            r["free"][chosen["SGD"]] = 50
        self.assertEqual(d.gate(runs, chosen, d.PHASES[0])["status"], "stop")


if __name__ == "__main__":
    unittest.main()
