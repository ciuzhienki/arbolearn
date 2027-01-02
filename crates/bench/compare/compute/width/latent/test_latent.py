"""Check the moment calculation, information boundaries, and decisions offline."""

import hashlib
import math
import tempfile
import unittest
from collections import Counter
from fractions import Fraction as F
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import observe as o
import report as a
import review


class Latent(unittest.TestCase):
    def test_moment_identity(self):
        # Integrate the two counts directly for independent trials and copied trials.
        p, r = F(1, 3), F(3, 4)
        for n in (4, 5, 6):
            probabilities = {(0, 0): F(1)}
            for t in range(n):
                new = Counter()
                for (x, y), weight in probabilities.items():
                    for i, u in enumerate((1 - p, p)):
                        for j, v in enumerate((1 - p, p)):
                            link = r if t else 0
                            new[x + i, y + j] += (
                                weight * u * (link * (i == j) + (1 - link) * v)
                            )
                probabilities = new
            d = sum((i - j) ** 2 * w for (i, j), w in probabilities.items())
            v = sum(
                (i * (n - i) + j * (n - j)) * w for (i, j), w in probabilities.items()
            )
            self.assertEqual(sum(probabilities.values()), 1)
            self.assertEqual((n - 1) * d / v, 1 - F(n - 1, n) * r)

    def test_projection_and_matches(self):
        self.assertEqual(o.equal_probability(1), F(2, 3))
        for n, num, den in ((4, 128, 315), (5, 256, 693), (6, 1024, 3003)):
            self.assertEqual(o.equal_probability(n), F(num, den))
            self.assertEqual(o.effective(n, 0, 0, 32)[0], 2 * n)
            minimum = F(2 * n * n, 2 * n - 1)
            self.assertEqual(o.effective(n, 0, 1, 32), (minimum,) * 3)
            self.assertEqual(o.effective(n, 1024, 1, 0), (2 * n,) * 3)
            for matches in range(33):
                total = 32 * (2 * den // 3 - num)
                copy = min(total, max(0, matches * den - 32 * num))
                self.assertEqual(
                    o.effective(n, 0, 0, matches)[2],
                    F(2 * n * n * total, n * total + (n - 1) * copy),
                )

    def test_monotone_equality_curve(self):
        for n in (4, 5, 6):
            self.assertAlmostEqual(a.equal_curve(n, 0.0), float(o.equal_probability(n)))
            self.assertAlmostEqual(a.equal_curve(n, 1.0), 2 / 3)
            estimates = [a.curve_rho(n, k) for k in range(33)]
            self.assertEqual(estimates, sorted(estimates))
            for k, r in enumerate(estimates):
                expected = min(2 / 3, max(k / 32, float(o.equal_probability(n))))
                self.assertAlmostEqual(a.equal_curve(n, n * r / (n - 1)), expected)

    def test_crossing_nominal_sizes(self):
        four = o.fit(4, [0] * 32, [2] * 32, 36)
        six = o.fit(6, [2] * 32, [2] * 32, 36)
        rows = (four,) * 4 + (six,) * 4
        for rule in ("nominal", "equal"):
            self.assertEqual(
                list(o.allocation(rows, rule, 16)), [4, 4, 0, 0, 0, 0, 0, 0]
            )
        for rule in ("eqsize", "moment", "raw"):
            self.assertEqual(
                list(o.allocation(rows, rule, 16)), [0, 0, 0, 0, 4, 4, 0, 0]
            )
        ids = (0,) * 4 + (160,) * 4
        with self.assertRaises(ValueError):
            o.allocation(rows, "moment", 16, ids)
        with self.assertRaises(ValueError):
            o.allocation(rows, "ids", 16)
        for budget in (16, 32):
            for rule in o.METHODS:
                widths = o.allocation(
                    rows, rule, budget, ids if rule == "ids" else None
                )
                self.assertEqual(2 * sum(widths), budget if rule != "zero" else 0)

    def test_williams_blocks(self):
        orders = [list(o.order(i, True)) for i in range(96)]
        for cell in o.CELLS:
            names = [dict(x)[cell] for x in orders[:24]]
            positions = Counter((j, x) for plan in names for j, x in enumerate(plan))
            edges = Counter(pair for plan in names for pair in pairwise(plan))
            self.assertEqual((len(positions), set(positions.values())), (144, {2}))
            self.assertEqual((len(edges), set(edges.values())), (132, {2}))
            slots = {
                (i, plan.index("moment"))
                for group in orders
                for i, (key, plan) in enumerate(group)
                if key == cell
            }
            self.assertEqual(len(slots), 96)

    def test_guard_and_counted_visits(self):
        m = o.fit(4, [0] * 32, [0] * 32, 19)
        i = m.order[0]
        idle = f"{i},{i},{i},0,1,0"
        active = f"{i},{i},{i},8,1,8,0,0,0,0"
        row = [
            "D",
            "low",
            "16",
            "moment",
            "0",
            "10",
            "1",
            "2",
            "3",
            "2",
            "2",
            active,
            active,
            *([idle] * 6),
        ]

        def parse(fields):
            return o.decision(
                fields, ("low", 16), "moment", [m] * 8, [[0] * 32] * 8, [4, 4] + [0] * 6
            )

        expected = parse(row)
        self.assertEqual(expected.actions, bytes([i] * 8))
        for key, value in [
            (4, "128"),
            (5, "9"),
            (11, active[:-1] + "1"),
            (12, idle),
            (-1, active),
        ]:
            bad = row.copy()
            bad[key] = value
            with self.assertRaises(ValueError):
                parse(bad)
        with self.assertRaises(ValueError):
            parse(row[:-1])
        row[5:7] = ["13", "4"]
        self.assertEqual(expected[:-1], parse(row)[:-1])
        self.assertEqual(len(o.risks()), 2195)

    def test_corrected_limits(self):
        n = 4224
        lower = sum(math.comb(n, j) * 19 ** (n - j) for j in range(167))
        self.assertLess(1600 * lower, 20**n)
        self.assertGreater(1600 * (lower + math.comb(n, 167) * 19 ** (n - 167)), 20**n)
        self.assertLess(a.upper(166, n), 0.05)
        self.assertGreater(a.upper(167, n), 0.05)
        self.assertLess(a.upper(0, 144), 0.05)
        self.assertGreater(a.upper(0, 143), 0.05)
        self.assertAlmostEqual(a.critical(87), 3.3363112563)
        self.assertFalse(a.mean_gate([1] * 4)[-1])
        self.assertFalse(a.risk_gate([False] * 1000, [True] * 500 + [False] * 500)[-1])

    def test_timing_and_selection(self):
        arms = {
            "w2": SimpleNamespace(times=(100,)),
            "moment": SimpleNamespace(times=(103,)),
        }
        group = [
            SimpleNamespace(panel=p, table_ns=(2112 * 10_000,), arms=arms)
            for p in o.BLIND
            for _ in range(48)
        ]
        self.assertAlmostEqual(a.timing(group, "w2", 1.02, 4)[6], -0.001)
        with self.assertRaises(ValueError):
            a.timing(group[:-1], "w2", 1.02, 4)

        def panel(values):
            runs = {
                name: SimpleNamespace(actions=(i,) * 8)
                for i, name in enumerate(o.FIXED)
            }
            return {
                o.CELLS[0]: [
                    SimpleNamespace(labels={"stable": (values,) * 8}, arms=runs)
                ]
            }

        panels = {"dev": panel((1, 1, 2)), "validation": panel((2, 3, 2))}
        self.assertEqual(a.select(panels)[0][o.CELLS[0]], "w2")

    def test_missing_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                review.filenames(folder, ["dev"])
            with self.assertRaises(ValueError):
                list(o.read(folder / "absent", [], hashlib.sha256()))


if __name__ == "__main__":
    unittest.main()
