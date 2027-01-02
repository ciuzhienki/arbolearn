"""Offline checks for paired sampling and the variance guard."""

import math
import random
import statistics
import tempfile
import unittest
from pathlib import Path

import data
import review
import stats


class ShrinkTests(unittest.TestCase):
    def test_packed_bootstrap_is_direct_stratified_sampling(self):
        streams = [
            [(-1) ** (i + j) * (i * 3 + j) / 1024 for i in range(24)] for j in range(18)
        ]
        draws = 128
        actual = list(stats.resampled(streams, draws, 6170))
        rng = random.Random(6170)
        for k in range(draws):
            indices = rng.choices(range(12), k=12) + rng.choices(range(12, 24), k=12)
            for values, observed in zip(streams, actual, strict=True):
                self.assertEqual(
                    observed[k], sum(values[i] for i in indices) * stats.SCALE
                )
        with self.assertRaises(ValueError):
            stats.columns([[1.0, 16.0]])
        cells = [streams[j : j + 3] for j in range(0, 18, 3)]
        limits = list(stats.bootstrap(cells, draws))
        self.assertEqual(len(limits), 36)
        for i in range(6):
            u, b, s = actual[i * 3 : i * 3 + 3]
            for (candidate, base), bounds in zip(
                ((u, None), (b, u), (b, None), (s, u), (s, None), (s, b)),
                limits[6 * i : 6 * i + 6],
                strict=True,
            ):
                deltas = [
                    (x - y) / (24 * stats.SCALE)
                    for x, y in zip(candidate, base or [0] * draws, strict=True)
                ]
                self.assertEqual(bounds, (min(deltas), max(deltas)))

    def test_exact_binomial_bound_and_effect_threshold(self):
        for n in (6, 15, 32):
            for k in range(n):
                p = stats.upper(k, n)
                prob = sum(
                    math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1)
                )
                self.assertAlmostEqual(prob, stats.ALPHA)
        self.assertLess(stats.upper(20, 4096), 0.01)
        self.assertGreater(stats.upper(21, 4096), 0.01)
        for delta, status in ((0.0002, "parity"), (0.002, "gain"), (-0.002, "loss")):
            self.assertEqual(stats.verdict([delta] * 4096, (delta, delta))[-1], status)

    def test_intervals_exclude_the_empty_late_average(self):
        for n in (6, 7):
            values = list(range(n))
            blocks = list(zip(values, [4.0] * n, strict=True))
            m, base, lag, noise = data.uncertainty(blocks, 28)
            self.assertAlmostEqual(m, statistics.mean(values))
            self.assertAlmostEqual(base, statistics.variance(values) / n)
            self.assertAlmostEqual(noise, 4 / (n * 28))
            self.assertGreater(lag, base)
            self.assertLess(data.fraction(m, lag), data.fraction(m, base))
        self.assertEqual(data.weights("swa7", 3), [0.0, 0.0, 1.0])
        self.assertEqual(data.fraction(-1.0, 0.0), 0.0)
        self.assertEqual(data.fraction(0.0, 0.0), 0.0)

    def test_order_and_missing_inputs(self):
        self.assertEqual(data.policy([0.0, 1.0, 1.0] * 30), bytes([1] * 30))
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(ValueError, "missing shrink records"),
        ):
            review.report(Path(folder))


if __name__ == "__main__":
    unittest.main()
