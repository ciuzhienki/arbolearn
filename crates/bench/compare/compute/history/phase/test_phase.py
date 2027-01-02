"""Synthetic checks for the phase study. No experimental records are required."""

import io
import math
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import check
import effects as f
import ledger
import phase_data as p


def fixture():
    # Each rule and each grid has its own recoverable identifier.
    policies = {g: [(g, i) for i in range(7)] for g in p.SLOTS}
    truth = {g: [float(j == i) for j in range(7)] for i, g in enumerate(p.SLOTS)}
    return p.Record(
        "recovery", 0, 336, truth, (), (1, 2, 3, 4, 5), policies, ("L", "Q")
    )


class PhaseTests(unittest.TestCase):
    def test_grids(self):
        for t in p.BUDGETS:
            slots = p.schedules(t)
            for label, steps in slots.items():
                self.assertEqual(len(steps), 9)
                self.assertEqual(tuple(sorted(set(steps))), steps)
                self.assertGreater(steps[0], 0)
                self.assertEqual(steps[-1], t if label[0] == "T" else t * 3 // 4)
            for tag in ("N", "T"):
                r, m, a = (slots[tag + g] for g in "RMA")
                self.assertEqual((a[0], sum(a), a[-1]), (m[0], sum(m), m[-1]))
                self.assertNotEqual(sum(i * i for i in a), sum(i * i for i in m))
                self.assertTrue(all(i % 28 == 0 for i in a))
                self.assertEqual([i % 28 for i in r], [i % 28 for i in m])
            for tag in "RMA":
                self.assertEqual(
                    tuple(i + t // 4 for i in slots["N" + tag]), slots["T" + tag]
                )

    def test_policy_sources(self):
        row = fixture()
        control, _ = p.tune([row])
        self.assertEqual(control[row.task, row.t], tuple(range(6)))
        self.assertEqual(p.anchors(control)[row.task, row.t], (0, 5))
        names = f.policies(row, control[row.task, row.t])
        self.assertEqual(names["S"], ("TA", 1))
        self.assertEqual(names["H"], ("NR", 1))
        self.assertEqual(names["shift"], ("TR", 1))
        self.assertEqual(names["matched"], ("TA", 4))
        self.assertEqual(names["late"], ("TA", 5))
        self.assertEqual(names["reuse"], ("TA", 3))
        self.assertEqual(names["early"], ("TA", 2))
        self.assertNotEqual(names["K_NR"], names["tuned_NR"])
        self.assertEqual(set(names), set(ledger.methods()))
        self.assertEqual(set(names), {x for pair in f.CONTRASTS for x in pair})

    def test_ties_and_bad_ranks(self):
        table = [(0.0, 0)] * 90
        policies = [bytes(30)] * 7

        def decode(index, score):
            raw = io.BytesIO(p.d.RANK.pack(index, *([score] * 7)))
            return p.inspect_rank(raw, policies, table, 84, 4)[0]

        self.assertEqual(decode(4, 0.0), 4)
        for winner, v in ((2, 0.0), (4, 0.01), (4, math.nan)):
            with self.assertRaises(ValueError):
                decode(winner, v)

    def test_reference(self):
        for task in p.TASKS:
            laws = p.e.laws(task, p.e.MIDPOINTS)
            policy = bytes((3 * i + i // 6) % 3 for i in range(96))
            value = f.confirm.evaluate(task, policy)[0]
            discounted = 0.0
            for start in range(96):

                def walk(i, laws=laws, policy=policy):
                    probability, r, b = laws[3 * i + policy[i]]
                    if i % 6 >= 4:
                        return r + probability * b
                    j = i // 2 * 2 + 2
                    return (
                        r
                        + probability * b
                        + 0.95
                        * ((1 - probability) * walk(j) + probability * walk(j + 1))
                    )

                discounted += walk(start)
            self.assertAlmostEqual(value, discounted / 96, places=12)

    def test_duration_and_selection_charge(self):
        fixed = tuple(range(6))
        for t in p.BUDGETS:

            def row(name, t=t):
                return ledger.standalone(name, t, fixed, Counter(), 64)

            self.assertEqual(row("H")[1], 3 * t // 4)
            self.assertEqual(row("S")[1], t)
            self.assertEqual(row("S")[4], row("late")[4])
            self.assertEqual(row("S")[4], row("matched")[4])
            self.assertEqual(row("reuse")[4], 4 * row("S")[4])
            self.assertEqual(row("early")[4], 3 * row("S")[4])
            self.assertEqual(row("S")[7:11], (108, 14 * 1816, 64 * t // 4, 6 * 1816))
            self.assertEqual(
                row("shift")[7:11], (102, 14 * 1816, 64 * t // 4, 5 * 1816)
            )
            self.assertEqual(row("K_TA")[7:11], (9, 1816, 0, 0))
            self.assertEqual(row("local")[11], 288)
            self.assertEqual(row("quadratic")[11], 432)

    def test_family_and_tail(self):
        self.assertEqual(len(set(f.CONTRASTS)) * 4, 108)
        self.assertEqual(f.FAMILY, 108)
        self.assertEqual(math.ceil(f.TAIL * f.DRAWS), 16)
        self.assertEqual(
            f.decision(0.001, 0.002, 0.0002, 0.001, 0.012, 0.001), "forward_risk"
        )
        self.assertEqual(
            f.decision(-0.002, -0.001, -0.0002, -0.001, 0.012, 0.001), "loss"
        )
        self.assertEqual(
            f.decision(-0.0003, 0.0002, 0.0002, -0.0001, 0.001, 0.001), "parity"
        )
        self.assertEqual(f.decision(0.001, 0.002, -0.0001, 0.002, 0.001, 0.001), "open")
        self.assertLess(f.upper(5, f.N), 0.01)
        self.assertGreater(f.upper(6, f.N), 0.01)
        for i in range(10):
            u = f.upper(i, f.N)
            cdf = sum(
                math.comb(f.N, j) * u**j * (1 - u) ** (f.N - j) for j in range(i + 1)
            )
            self.assertAlmostEqual(cdf, f.TAIL, places=13)

    def test_paired_draws(self):
        constant = [0.25] * 8
        values = [1.5, -1.0, 0.2, 1.0, 0.4, -0.25, 0.0, 0.0]
        draws = list(f.stats.resampled([values, constant], 32, 90271))
        rng = random.Random(90271)
        for v, c in zip(*draws, strict=True):
            sample = rng.choices(values[:4], k=4) + rng.choices(values[4:], k=4)
            self.assertAlmostEqual(v / f.stats.SCALE, sum(sample), places=11)
            self.assertEqual(c, 2 * f.stats.SCALE)

    def test_additive_paths(self):
        scores = {"H": 1.0, **{"K_" + g: float(2**i) for i, g in enumerate(p.SLOTS)}}
        first, last = f.balance(scores)
        self.assertEqual(first[1:], (0.0, 7.0, 8.0, 16.0, 31.0))
        self.assertEqual(last[1:], (0.0, 28.0, 1.0, 2.0, 31.0))

    def test_strict_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                check.inventory(folder)
            for name in p.FILES:
                (folder / name).write_bytes(b"toy")
            original = check.inventory(folder)
            (folder / p.FILES[0]).write_bytes(b"changed")
            self.assertNotEqual(check.inventory(folder), original)
            with self.assertRaises(ValueError):
                check.check(folder, fresh=True)
            (folder / "extra").touch()
            with self.assertRaises(ValueError):
                check.inventory(folder)


if __name__ == "__main__":
    unittest.main()
