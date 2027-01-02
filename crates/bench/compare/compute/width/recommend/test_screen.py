"""Offline checks on the old search contract and paired score boundaries."""

import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from review import evidence
from score import ratio, select, severe
from trial import jobs, ranks, tree


class TestReaders(unittest.TestCase):
    def test_equal_priors(self):
        choices = list(ranks([(8, 1, 0.5, 0.0), (9, 1, 0.5, 1e-17)], 1e-16))
        self.assertEqual(choices[0], (9, False, True))
        self.assertEqual(choices[2], (8, True, False))

    def test_fused_rounding(self):
        a = [(4, 2, 0.9, 0.0), (5, 2, 0.1, 1.0), (6, 1, 0.1, 2.0)]
        self.assertEqual([x for x, _, _ in ranks(a, 1.0)], [4, 5, 4, 4, 6])

    def test_bad_evidence(self):
        words = [
            "D",
            "0",
            "32",
            "T16",
            "1",
            "32",
            "0",
            "0",
            "32",
            "0",
            "3",
            "0:0",
            "1",
            "0:16:0.5:1,1:16:0.5:0",
            "0,0,0,0,0,0",
            "0",
            "1,1,1,1,1,1",
            "1",
            "1",
        ]

        def parse(parts):
            return tree(parts, {0: 1, 1: 0}, None, Counter())

        self.assertTrue(all(x.action == 0 for x in parse(words).reads))
        for k, v in ((11, "1:0"), (14, "0,1,0,0,0,0"), (8, "30"), (10, "5")):
            modified = words.copy()
            modified[k] = v
            with self.assertRaises(ValueError):
                parse(modified)
        words[11] = "1:2"
        self.assertEqual(parse(words).guard, 1)

    def test_cluster_and_selection(self):
        d = [1, 2, 3, 4]
        self.assertEqual(ratio(d, d, [1, 1, 2, 2]), (1.0, 1.0, 1.0))
        self.assertEqual(select({"B": (1, 0, 10), "A": (1, 1, 10)}), "A")
        self.assertEqual(select({"B": (1, 0, 10), "A": (1, 1, 11)}), "B")
        self.assertFalse(severe("stock", -0.05))
        self.assertTrue(severe("game", -2))

    def test_missing(self):
        a = list(jobs("development", "salt", 1))
        self.assertEqual(len(a), 11)
        with TemporaryDirectory() as t, self.assertRaises(FileNotFoundError):
            evidence(Path(t), False)


if __name__ == "__main__":
    unittest.main()
