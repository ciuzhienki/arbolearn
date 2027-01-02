"""Small exact and floating-point controls. No data files, sampling, or training."""

import math
import unittest
from fractions import Fraction as F
from itertools import product

from certificate import bound_threshold, exact
from counts import GRID, classify
from family import (
    BARRIER,
    DELTA,
    EVENTS,
    LOWER,
    STEP,
    TINY,
    UPPER,
    affine,
    amplified,
    ceiling,
    event_masses,
    f32,
    margin,
    soft,
    soft_margin,
    threshold,
)


def weighted(weights, labels):
    return tuple(
        sum(w * x for w, x in zip(weights, col, strict=True))
        for col in zip(*labels, strict=True)
    )


def pooled(seq):
    return [sum(col) for col in zip(*seq, strict=True)]


def winner(labels, step=STEP):
    """Compare losses at the two codes directly using double precision."""

    def loss(k):
        logp = math.log(2 + math.exp(k * step))
        return math.fsum(
            y * (logp - (k * step if i == 2 else 0)) for i, y in enumerate(labels)
        )

    return min((-1, 1), key=loss) > 0


class TestMechanism(unittest.TestCase):
    def test_probabilities_and_signs(self):
        affine_rows = [affine(y, 2) for y in EVENTS]
        for y in affine_rows:
            self.assertEqual(sum(y), 1)
            self.assertGreaterEqual(min(y), 0)
        for delta, shared in product((DELTA, -DELTA, F(0)), (0, F(1, 2), 1)):
            w = event_masses(delta, shared)
            self.assertEqual(sum(w), 1)
            self.assertEqual(weighted(w, EVENTS), (-delta, -delta, 0))
            p = weighted(w, affine_rows)
            self.assertEqual(p, affine((-delta, -delta, 0), 2))
            self.assertEqual(margin(p), delta / 6)

    def test_shift_delay_and_adaptive_span(self):
        for y in EVENTS:
            discount = F(7, 8) ** 9
            ret = tuple(F(-5, 8) + discount * v for v in y)
            self.assertEqual(affine(ret, 2 * discount), affine(y, 2))
            with self.assertRaisesRegex(ValueError, "span"):
                affine(y, F(1, 2))
        # Winning one unit immediately or losing a quarter after a delay.
        w = F(1, 4), F(3, 4)
        rows = ((1, 0), (F(-1, 4), 0))
        self.assertEqual(weighted(w, rows), (F(1, 16), 0))
        self.assertGreater(weighted(w, [affine(y, 1) for y in rows])[0], F(1, 2))
        self.assertLess(weighted(w, [affine(y, abs(y[0])) for y in rows])[0], F(1, 2))

    def test_independent_expansion(self):
        for delta, shared in product((DELTA, -DELTA, F(0)), (0, F(1, 2), 1)):
            w = event_masses(delta, shared)
            for beta in (0.0, 0.01, 1.0, 16.0, 100.0):
                p = weighted(w, [soft(y, beta) for y in EVENTS])
                pred = soft_margin(delta, 2 * w[1], math.tanh(beta / 2))
                self.assertAlmostEqual(margin(p), pred, places=14)
                if shared == 0:
                    self.assertLessEqual(pred, ceiling(delta, 2 * w[1]))

    def test_effect_switches_with_dependence(self):
        # With the same marginal probabilities, a shared sign can reverse the preference.
        for delta in (DELTA, -DELTA):
            weights = event_masses(delta)
            self.assertLess(soft_margin(delta, 2 * weights[1], F(1, 2)), 0)
            self.assertGreater(soft_margin(delta, 0, F(1, 2)), 0)

    def test_codes(self):
        q = threshold(STEP)
        self.assertLessEqual(LOWER, q)
        self.assertLessEqual(q, UPPER)
        self.assertLess(ceiling(DELTA, 2 * event_masses(DELTA)[1]), BARRIER)
        self.assertGreater(DELTA / 6, UPPER)
        for delta in (DELTA, -DELTA):
            w = event_masses(delta)
            for encode in (lambda y: affine(y, 2), amplified):
                labels = weighted(w, [tuple(map(f32, encode(y))) for y in EVENTS])
                self.assertEqual(winner(labels), delta > 0)

    def test_population_window(self):
        # The threshold increases with h. Rational comparisons suffice at the endpoints.
        low, high = F(1150, 10**6), F(4536, 10**6)
        bound_threshold(F(1, 4), low, high)
        bound_threshold(F(1, 2), low, high)
        epsilon = F(1, 2**25)
        rounding = 6 * epsilon / (1 - 3 * epsilon)
        self.assertLess(ceiling(DELTA, 2 * event_masses(DELTA)[1]) + rounding, low)
        self.assertLess(high + 2 * F(TINY) + rounding, DELTA / 6)
        # A finer code can make conventional softmax sufficient even with fixed beta.
        limit = F(29, 10**5)
        bound_threshold(F(1, 8), F(0), limit)
        for d in (DELTA, -DELTA):
            score = soft_margin(d, 2 * event_masses(d)[1], F(3, 64))
            self.assertTrue(score > limit if d > 0 else score < 0)

    def test_negative_temperatures(self):
        # On a positive T excluded by the bound, a negative beta cannot help.
        r = 2 * event_masses(DELTA)[1]
        for z in (-1, F(-3, 64), F(-1, 2**20)):
            self.assertLess(soft_margin(DELTA, r, z), 0)
        # The bound using max(0,d) does require beta >= 0 elsewhere.
        self.assertGreater(soft_margin(-DELTA, r, F(-3, 64)), ceiling(-DELTA, r))

    def test_amplification(self):
        for y in EVENTS:
            p = amplified(y)
            self.assertAlmostEqual(sum(p), 1.0)
            self.assertGreaterEqual(min(p), 0)
            for a, b in zip(p, affine(y, 2), strict=True):
                self.assertLess(abs(a - b), TINY)
        # Keep the same margin barrier and integer decisions on a common h interval.
        hi = F(2588, 10**6)
        bound_threshold(F(37495, 10**5), LOWER, hi)
        bound_threshold(F(376, 1000), LOWER, hi)
        rounding = 6 * F(1, 2**25) / (1 - 3 * F(1, 2**25))
        self.assertLess(BARRIER + rounding, LOWER)
        error = 2 * F(TINY) + rounding
        for n in (1, 8, 32, 128, 512, 1024):
            k = math.floor(n * 6 * LOWER)
            self.assertGreater(LOWER - F(k, 6 * n), error)
            self.assertGreater(F(k + 1, 6 * n) - hi, error)

    def test_probability_storage(self):
        # Round an expected target once. Rounding every row first is a separate experiment.
        delta = F(1, 2**14)
        top = ceiling(delta, 2 * event_masses(delta)[1])
        self.assertEqual(f32((1 + 2 * top) / 3), f32((1 - top) / 3))
        y = list(map(f32, affine((-delta, -delta, 0), 2)))
        self.assertGreater(y[2], y[0])

    def test_independent_exhaustion(self):
        n = 4
        results = classify(n)
        rules = {
            "affine": lambda row: affine(row, 2),
            "amplified": amplified,
            **{
                z: lambda row, z=z: soft(row, 2 * math.atanh(z))
                for z in (0.0, 0.25, 0.75)
            },
        }
        for name, encode in rules.items():
            labels = [encode(y) for y in EVENTS]
            success = F()
            for delta in (DELTA, -DELTA):
                probs = event_masses(delta)
                for seq in product(range(4), repeat=n):
                    target = pooled([labels[i] for i in seq])
                    if winner(target) == (delta > 0):
                        success += math.prod(probs[i] for i in seq) / 2
            self.assertAlmostEqual(float(success), results[name], places=13)

    def test_binary_grouping(self):
        for beta in (0.25, 1.0, 4.0):
            for seq in product(EVENTS, repeat=4):
                # Unordered actions in a class share a training target.
                labels = [soft(((x + y) / 2, 0), beta) for x, y, _ in seq]
                risky, safe = pooled(labels)
                total_loss = -sum(sum(row) for row in seq) / 2
                self.assertAlmostEqual(safe - risky, total_loss * math.tanh(beta / 2))
                if total_loss != 0:
                    self.assertEqual(safe > risky, total_loss > 0)

    def test_three_codes_can_restore_both_winners(self):
        # Before the symmetric two-code example, zero gave a legal-order effect.
        for delta in (-DELTA, DELTA):
            beta = 2 * math.atanh(1 / 8)
            y = weighted(event_masses(delta), [soft(e, beta) for e in EVENTS])
            losses = [
                math.log(2 + math.exp(d)) - d * y[2] for d in (-1 / 64, 0.0, 1 / 64)
            ]
            k = losses.index(min(losses)) - 1
            self.assertEqual(k, 0 if delta > 0 else -1)

    def test_small_temperatures_and_fine_codes(self):
        for delta in (-DELTA, DELTA):
            y = weighted(event_masses(delta), [soft(e, 0.01) for e in EVENTS])
            self.assertEqual(winner(y, step=1 / 1024), delta > 0)

    def test_count_bounds(self):
        for n in (1, 8, 32, 128, 512, 1024):
            r = classify(n)
            for name, value in exact(n).items():
                self.assertAlmostEqual(float(value), r[name], places=13)
            self.assertAlmostEqual(r["grouped"], r["mean"], places=13)
            self.assertLessEqual(r["soft_upper"], r["mean"] + 1e-12)
            for z in GRID:
                self.assertLessEqual(r[z], r["soft_upper"] + 1e-12)
            self.assertAlmostEqual(r["amplified"], r["affine"], places=13)
        self.assertGreater(exact(128)["affine"] - exact(128)["soft_upper"], F(3, 100))


if __name__ == "__main__":
    unittest.main()
