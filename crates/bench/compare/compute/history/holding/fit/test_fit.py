"""Fast synthetic checks without the archive or a neural worker."""

import hashlib
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import review
from bank import BUDGETS, HISTORIES, case, direct, endpoints, pack, step
from replay import targets
from study import criteria, omit, one_length, pick, planner_results


class TestFit(unittest.TestCase):
    def test_corner_and_terminal_branches(self):
        self.assertEqual([step(0, j) for j in range(4)], [0, 4, 1, 0])
        self.assertEqual(step(1, 1), 11)
        self.assertEqual(step(14, 2), 12)

    def test_nested_bank(self):
        c = case(0, b"synthetic")
        self.assertEqual(c.tag, hashlib.sha256(c.packed(64)).hexdigest())
        self.assertNotEqual(c.tag, case(0, b"second").tag)
        s, t = c.packed(8), c.packed(64)
        self.assertEqual(s[2:-352], t[2:-2816])
        for j in range(44):
            self.assertEqual(s[-352 + 8 * j :][:8], t[-2816 + 64 * j :][:8])

    def test_exact_ties(self):
        c = case(0, b"synthetic")
        c.bank = [bytes([11] * 64) for _ in range(44)]
        self.assertEqual(pack(direct(c, 8)), pack(tuple(m[0] for m in c.order)))
        for j in range(11):
            c.bank[4 * j + 2] = bytes([12] * 64)
        self.assertEqual(direct(c, 64), (2,) * 11)

    def test_feedback(self):
        rows = [
            Counter([0] * 8),
            Counter([12] * 8),
            Counter([0, 12] * 4),
            Counter([11, 12] * 4),
        ]
        rows.extend(Counter([11] * 8) for _ in range(40))
        v = [0.25] + [0.0] * 10
        r = targets("R", rows, 8, v)
        g = targets("G", rows, 8, v)
        self.assertEqual(r[0], [(0.0, 1)])
        self.assertEqual(g[0], [(0.99, 1)])
        self.assertAlmostEqual(g[2][0][0], 0.995)
        self.assertEqual(targets("I", rows, 8, v)[3], [(0.0, 4), (1.0, 4)])
        self.assertEqual(targets("D", rows, 8, v)[3], [(0.5, 1)])

    def test_opportunity(self):
        floor, top = endpoints()
        plans = {
            n: [
                SimpleNamespace(
                    reward=value, setup=0, fit=1, avg=0, export=0, query=0, total=1
                )
            ]
            * HISTORIES
            for n, value in zip(BUDGETS, (floor, top), strict=True)
        }
        stats = {key: [] for key in review.HEADERS}
        self.assertEqual(
            planner_results(plans, {n: [1] * HISTORIES for n in BUDGETS}, stats), [8]
        )
        self.assertEqual([row[-1] for row in stats["opportunity"]], [1, 0])

    def test_tie_order(self):
        choices = {
            ("D", 0, "L", 4): 0.6,
            ("I", 0, "U", 3): 0.6 - 1e-11,
            ("H14", 0, "L", 3): 0.6,
        }
        self.assertEqual(pick(choices), ("I", 0, "U", 3))
        choices["I", 0, "L", 3] = 0.6
        self.assertEqual(pick(choices), ("I", 0, "L", 3))

    def test_nested_choice(self):
        def observed(z):
            return SimpleNamespace(reward=z)

        choices = [(m, i, "L", 4) for m in ("D", "G") for i in range(2)]
        records = [
            {
                (m, i, t, "L"): observed(v)
                for m in ("D", "G")
                for i in range(2)
                for t in (192, 768)
                for v in [0.6 if i == 0 else (1.0 if k == 0 or t == 192 else 0.0)]
            }
            for k in range(3)
        ]
        self.assertEqual(one_length(choices, records, 192), ("D", 1, "L", 4))
        self.assertEqual(one_length(choices, records, 768), ("D", 0, "L", 4))
        self.assertEqual(omit(choices, records, 0), ("G", 0, "L", 4))
        self.assertEqual(omit(choices, records, 1), ("G", 1, "L", 4))

    def test_one_history_counted_once(self):
        d = [-0.05] + [0.10] * 7
        trials = {(192, "P"): d, (768, "F+"): d}
        self.assertEqual(criteria(trials), (True, -0.05, 1, True))
        trials[768, "F+"] = d[::-1]
        self.assertEqual(criteria(trials), (True, -0.05, 2, False))
        self.assertFalse(criteria({(192, "P"): [0.01] * 8})[0])
        self.assertFalse(criteria({(768, "F"): [-0.01] * 8})[0])

    def test_absent_archive(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(review, "locked", return_value="fake"),
        ):
            with self.assertRaisesRegex(ValueError, "missing holding"):
                review.review(Path(tmp) / "none")
            with self.assertRaisesRegex(ValueError, "archive inventory"):
                review.review(Path(tmp))

    def test_source_lock(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(review, "HERE", Path(tmp)),
            patch.object(review, "sources", return_value="candidate"),
        ):
            (Path(tmp) / "source.sha256").write_text("original")
            with self.assertRaisesRegex(ValueError, "source manifest"):
                review.locked()


if __name__ == "__main__":
    unittest.main()
