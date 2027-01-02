"""Offline checks for allocation, numerical limits, and record validation."""

import gzip
import hashlib
import math
import tempfile
import unittest
from collections import Counter
from itertools import pairwise, product
from pathlib import Path

import analysis as a
import reference as r
import review


class Audit(unittest.TestCase):
    def test_known_duplicates(self):
        masks = [(3, 1)] * 32
        row = r.fit(masks, 2, 1, 54)
        self.assertEqual((row.n, row.counts[0]), (3, 2))
        self.assertEqual(row, r.fit([(3, 0)] * 32, 2, 1, 54))
        self.assertEqual(r.fit([(3, 2)] * 32, 2, 1, 54).counts[0], 3)
        other = r.fit([(2, 1)] * 32, 3, 3, 54)
        independent = r.fit(masks, 2, 0, 54)
        rows = [independent, other, row, *([independent] * 5)]
        self.assertEqual(r.allocation(rows, "count", 16), (0, 4, 4, 0, 0, 0, 0, 0))
        self.assertEqual(r.allocation(rows, "nominal", 16), (4, 0, 4, 0, 0, 0, 0, 0))
        self.assertEqual(r.allocation(rows, "shift", 16), (4, 4, 0, 0, 0, 0, 0, 0))
        for budget in (16, 32):
            for name in r.METHODS:
                self.assertEqual(
                    2 * sum(r.allocation(rows, name, budget)),
                    0 if name == "zero" else budget,
                )

    def test_value_by_direct_enumeration(self):
        n = 2
        k = (2, 1, 1, 0)
        weights = [
            [math.comb(x + h, h) * math.comb(n - x + 16 - h, 16 - h) for h in range(17)]
            for x in k
        ]
        den = math.prod(map(sum, weights)) * (n + 18)
        num = 0
        risks = r.risks()
        for i, j, z, y in product(range(17), repeat=4):
            winner = max(1 + j, 1 + z, y)
            diff = winner - i - 2
            if diff > 0 and risks[n, i + 2, winner] <= 500:
                num += (
                    diff * weights[0][i] * weights[1][j] * weights[2][z] * weights[3][y]
                )
        self.assertEqual((18_000_000 * num + den) // (2 * den), r.gains()[n, k])
        self.assertEqual((len(r.gains()), len(r.risks())), (7616, 4770))
        self.assertTrue(all(r.SCALE % (n + 18) == 0 for n in r.LEVELS))

    def test_balanced_positions_and_predecessors(self):
        order = [list(r.order(i)) for i in range(32)]
        for lane in zip(*order, strict=True):
            self.assertEqual(set(Counter(c for c, _ in lane).values()), {8})
        for cell in r.CELLS:
            plans = [dict(x)[cell] for x in order]
            counts = Counter(
                (j, name) for names in plans for j, name in enumerate(names)
            )
            transitions = Counter((x, y) for names in plans for x, y in pairwise(names))
            self.assertEqual((len(counts), set(counts.values())), (64, {4}))
            self.assertEqual((len(transitions), set(transitions.values())), (56, {4}))

    def test_risk_and_time(self):
        # At probability 1/20 compare the exact integer binomial numerator with the registered tail.
        n = 4224
        low = sum(math.comb(n, j) * 19 ** (n - j) for j in range(168))
        self.assertLess(1120 * low, 20**n)
        self.assertGreater(1120 * (low + math.comb(n, 168) * 19 ** (n - 168)), 20**n)
        self.assertLess(a.upper(167, n), 0.05)
        self.assertGreater(a.upper(168, n), 0.05)
        self.assertFalse(a.mean_gate([1.0] * 4)[-1])
        self.assertFalse(a.risk_gate([False] * 4, [False] * 4)[-1])
        self.assertAlmostEqual(a.critical(65), 3.2580173069)
        self.assertAlmostEqual(a.variance([1.0, 0.0, -1.0], 1), 3.0)
        with self.assertRaises(ValueError):
            a.timing([], "w4", 1.02, 4)

    def test_decision_evidence(self):
        menu = r.fit([(0, 0)] * 32, 2, 0, 54)
        i = menu.order[0]
        zero = f"{i},{i},{i},0,1,0"
        paid = f"{i},{i},{i},8,1,8,0,0,0,0"
        row = [
            "D",
            "independent",
            "16",
            "w4",
            "0",
            "10",
            "1",
            "2",
            "3",
            "2",
            "2",
            paid,
            paid,
            *([zero] * 6),
        ]

        def parse(values):
            return r.decision(
                values, ("independent", 16), "w4", [menu] * 8, [[0] * 32] * 8
            )

        expected = parse(row)
        new = row.copy()
        new[5:7] = ["13", "4"]
        self.assertEqual(expected[:-1], parse(new)[:-1])
        for key, value in [
            (4, "128"),
            (5, "9"),
            (11, paid[:-1] + "1"),
            (12, zero),
            (-1, paid),
        ]:
            new = row.copy()
            new[key] = value
            with self.assertRaises(ValueError):
                parse(new)
        with self.assertRaises(ValueError):
            parse(row[:-1])

    def test_inputs_and_tables(self):
        with self.assertRaises(ValueError):
            r.menu(["R", "15"], r.Stream(42), r.Stream(43))
        entries = [str(t[k]) for t in (r.risks(), r.gains()) for k in sorted(t)]
        row = ["T", "1", "1", *entries]
        self.assertEqual(r.check_tables(row), (1, 1))
        with self.assertRaises(ValueError):
            r.check_tables([*row[:-1], "1"])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                review.filenames(folder, ["dev"])
            path = folder / "dev.tsv.gz"
            with gzip.open(path, "wt") as f:
                f.write("\t".join(row) + "\n")
            with self.assertRaisesRegex(ValueError, "short panel"):
                list(r.read(path, [("dev", 0, 0)], hashlib.sha256()))
            with self.assertRaises(ValueError):
                review.filenames(folder, [])


if __name__ == "__main__":
    unittest.main()
