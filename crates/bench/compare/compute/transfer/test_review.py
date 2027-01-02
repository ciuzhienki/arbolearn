# usage: python3 -BS test_review.py
"""Small offline checks for the independent reconstruction."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from replay import Draw, cases, match_routes, policy, score
from review import bound, choices, contrast, review, tune


class TransferTests(unittest.TestCase):
    def test_permutations_and_missing_edges(self):
        terminals = "ACCDBCDE"
        self.assertEqual(
            match_routes(terminals, terminals[::-1]), tuple(reversed(range(8)))
        )
        self.assertIsNone(match_routes(terminals, "CCCDBCDE"))

    def test_generator_and_cost(self):
        rng = Draw(9)
        self.assertEqual([rng(1 << 16) for _ in range(4)], [39258, 28163, 13018, 57921])
        first = next(cases(6510000, False))
        self.assertEqual(first.prefix[3:5], ["170", "98"])
        self.assertEqual(first.prefix[6:9], ["24", "8", "24"])
        self.assertEqual(len(first.tapes), 96)

    def test_hidden_payoffs_and_corruption(self):
        stages = [(0, (2, -2, -2, -2, -1, -2, -2, -2))] * 24
        result = score("48,24,0,72," + "0" * 24, stages, 3)
        self.assertEqual(result.thirds, (16,) * 3)
        self.assertEqual(result.tapes, (6,) * 8)
        for key in ("48,24,1,72,", "48,24,0,71,", "0,24,0,72,"):
            with self.assertRaises(ValueError):
                score(key + "0" * 24, stages, 3)
        with self.assertRaises(ValueError):
            score("48,24,0,72," + "8" * 24, stages, 3)

    def test_ties_prior_and_censoring(self):
        stages = [(0, (-2,) * 8)] * 4
        neutral = ((0.5,) * 8, tuple(range(8)), 0)
        self.assertEqual(policy(neutral, 0, 0, stages), "0123")
        preferred = (*neutral[:2], 1 << 4)
        self.assertEqual(policy(preferred, 1, 0, stages), "4012")

    def test_inference(self):
        self.assertAlmostEqual((1 - bound(0, 256)) ** 256, 0.05 / 108)
        self.assertEqual(bound(256, 256), 1)
        self.assertGreater(bound(1, 256), bound(0, 256))
        self.assertEqual(contrast([1, 1, 1]), (1.0, 1.0, 1.0, False))
        self.assertFalse(contrast([-1, 1])[3])

    def test_fixed_selection(self):
        values = {h: dict.fromkeys(choices(), 8) for h in (12, 48)}
        values[12]["full", 4, 0.25] = 10
        values[48]["full", 0, 0.25] = 20
        settings, _ = tune(values)
        self.assertEqual(settings[12, "fixed_full"], ("full", 4, 0.25))
        self.assertEqual(settings[12, "mix_primitive"], ("primitive", 0, 0.25))
        self.assertEqual(settings[48, "fixed_full"], ("full", 1, 0))

    def test_missing_or_incomplete_records(self):
        with TemporaryDirectory() as directory:
            records = Path(directory)
            with self.assertRaisesRegex(ValueError, "missing transfer records"):
                review(records, pilot=True)
            for label in ("develop", "validate"):
                (records / f"{label}.tsv.xz").touch()
            with self.assertRaisesRegex((ValueError, EOFError), "truncated|ended"):
                review(records, pilot=True)


if __name__ == "__main__":
    unittest.main()
