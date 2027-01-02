"""Local identities and reproducible counterexamples with no study data."""

import itertools
import math
import unittest
from fractions import Fraction

from bounds import divisor, evaluate_policy, model, revise, value_width


def pair(probability, reward=0):
    constant = (probability, probability)
    return (
        model.Row(0.5, (0.0, 0.0), constant),
        model.Row(0.5, (reward, reward), constant),
    )


class Bounds(unittest.TestCase):
    def test_earlier_transition_and_actual_readout(self):
        rows = [pair(0.75), pair(0.0)]
        guess = [1.0, 1.0]
        local = model.solve_rows(rows, guess, 1.0)
        report = model.readout(rows, local, guess, 1.0)
        self.assertEqual(report.decisions[1][1][0], 0)
        self.assertEqual(report.decisions[0][0][0], 0.75)
        self.assertEqual(value_width(rows, local, guess), 0.75)
        # Pairing a discrepancy with its own transition would give zero.
        self.assertEqual(rows[1][1].transition[1], 0.0)
        with self.assertRaises(ValueError):
            value_width(
                rows,
                local,
                [1, 0],
            )
        with self.assertRaises(ValueError):
            value_width(rows, local[:-1], guess)

    def test_real_bound_for_arbitrary_discrepancies(self):
        for signs in itertools.product([-1, 0, 1], repeat=3):
            for mass in itertools.product([0.0, 0.5, 1.0], repeat=3):
                rows = [*(pair(p) for p in mass), pair(0)]
                guess = [*signs, 1]
                local = model.solve_rows(rows, guess, 1.0)
                reported = model.readout(rows, local, guess, 1.0)
                revised = revise(rows, local, guess, 1.0, reported)
                expected = sum(abs(x) * p for p, x in zip(mass, signs, strict=True))
                self.assertEqual(revised.value_bound, expected)
                for t, decisions in enumerate(revised.decisions):
                    actual = sum(
                        p * x for p, x in zip(mass[t:], signs[t:], strict=True)
                    )
                    self.assertEqual(decisions[0][0], actual)
                    self.assertLessEqual(abs(actual), expected)

    def test_nonuniform_prior_needs_a_different_constant(self):
        p = Fraction(1, 9)

        def gap(z):
            return (1 - p) / (1 - z) - p / z

        low, high = Fraction(1, 4), Fraction(1, 3)
        slope = (high - low) / (gap(high) - gap(low))
        self.assertEqual(slope, Fraction(9, 28))
        self.assertGreater(slope, Fraction(1, 4))
        self.assertAlmostEqual(float(divisor(p)), 3.0)
        for prior in [0.0, 1.0, math.nan]:
            with self.assertRaises(ValueError):
                divisor(prior)

    def test_bound_attained_in_the_infinitesimal_limit(self):
        for p in (0.125, 0.25, 0.5, 0.875):
            z = math.cbrt(p) / (math.cbrt(p) + math.cbrt(1 - p))
            gap = (1 - p) / (1 - z) - p / z
            high, low = [model.policy(0.0, gap + h, p, 1.0)[1] for h in (1e-5, -1e-5)]
            self.assertAlmostEqual((high - low) / 2e-5, 1 / divisor(p), places=9)

    def test_gaps_propagate_the_return_of_the_executed_policy(self):
        row = model.Row(0.5, (0, 1), (0.0, 0.0))
        rows = [(row, row)] * 2
        # Feed wrong raw predictions to make accidental reuse apparent.
        policies = [[(70.0, 0.6, -3.0)] * 2, [(2000.0, 0.6, -4.0)] * 2]
        reference = [[(1, 0.5, 1)] * 2, [(0.5, 0.5, 1)] * 2]
        res = evaluate_policy(rows, policies, reference)
        self.assertAlmostEqual(res.gain, 0.2)
        self.assertAlmostEqual(res.root_error, 0.2)
        self.assertAlmostEqual(res.bound, 0.2)
        self.assertEqual(res.loss, 0)
        policies[0][0] = (0, 0.3, -1)
        res = evaluate_policy(rows, policies, reference)
        self.assertAlmostEqual(res.loss, 0.1)

    def test_returns_can_differ_when_actions_match(self):
        # Same three-stage model as the counterexample in temporal/math.md.
        a = model.Row(0.5, (0, 0), (0, 1))
        b = model.Row(0.5, (1, 1), (0, 0))
        z = model.Row(0.5, (0, 0), (0, 0))
        rows = [(a, a), (a, b), (z, b)]
        exact = model.serial(rows, 1)
        local = model.solve_rows(rows, [0.5, 1, 1], 1)
        predictions = [[d[:3] for d in pair] for pair in local]
        returns = evaluate_policy(rows, predictions, exact)
        self.assertTrue(
            all(
                (d[2] > 0) == (e[2] > 0)
                for p, q in zip(predictions, exact, strict=True)
                for d, e in zip(p, q, strict=True)
            )
        )
        self.assertGreater(returns.root_error, 0.01)
        self.assertLess(returns.root_error, 0.02)


if __name__ == "__main__":
    unittest.main()
