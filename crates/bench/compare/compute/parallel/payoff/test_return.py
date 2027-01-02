"""Check execution, residuals, and control bounds without stored data."""

import sys
import unittest
from dataclasses import replace
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from pathlib import Path

from ranges import compare, shape, suffix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "curvature"))
from reference import Row, dot, exact


def forward(layers, policies, terminal, start):
    """Run an open set of policy rows by propagating occupancy forward."""
    mass = [D(i == start) for i in range(len(layers[0]))]
    result = D(0)
    for layer, choices in zip(layers, policies, strict=True):
        nxt = [D(0)] * len(layer[0].transition[0])
        for row, policy, occupancy in zip(layer, choices, mass, strict=True):
            for p, g, transition in zip(
                policy, row.rewards, row.transition, strict=True
            ):
                w = p * occupancy
                result += w * g
                for index, chance in enumerate(transition):
                    nxt[index] += w * chance
        mass = nxt
    return result + dot(mass, terminal)


class Execution(unittest.TestCase):
    def test_raw_policy_on_unequal_supports(self):
        self.enterContext(localcontext()).prec = 65
        zero, one, two = D(0), D(1), D(2)
        half = one / two
        a = Row((half, half), one, (half, zero), ((one, zero), (zero, one)))
        b = Row(
            (one / 4, half, one / 4),
            one / 5,
            (one, zero, -half),
            ((half, half), (one, zero), (zero, one)),
        )
        terminal = half, -one
        eps = D("1e-54")
        for player in [1, -1]:
            layers = ((a, b), (replace(a, sense=player), b), (b, a), (a, b))
            ref = exact(layers, terminal)
            for sign, offset in product((-1, 1), (zero, D(1000))):
                # Make the supplied values solve the perturbed model exactly.
                perturbed = []
                ranges = []
                for t, layer in enumerate(layers):
                    err = []
                    rows = []
                    for s, row in enumerate(layer):
                        e = tuple(
                            offset + sign * D(i - s) / (20 + t)
                            for i in range(len(row.prior))
                        )
                        rows.append(
                            replace(
                                row,
                                rewards=tuple(
                                    x + y for x, y in zip(row.rewards, e, strict=True)
                                ),
                            )
                        )
                        err.extend(e)
                    perturbed.append(tuple(rows))
                    ranges.append((min(err), max(err)))
                u = exact(perturbed, terminal)
                rules = tuple(
                    tuple(row.at(u[t + 1]) for row in layer)
                    for t, layer in enumerate(perturbed)
                )
                policies = tuple(tuple(v.policy for v in pair) for pair in rules)
                gradient = tuple(tuple(v.slope for v in pair) for pair in rules)
                for t, layer in enumerate(layers):
                    lo = sum(x for x, _ in ranges[t:])
                    hi = sum(y for _, y in ranges[t:])
                    for s in range(len(layer)):
                        v = ref[t][s]
                        j = forward(layers[t:], policies[t:], terminal, s)
                        self.assertLessEqual(abs(v - j), hi - lo + eps)
                        for diff in (u[t][s] - j, u[t][s] - v):
                            self.assertLessEqual(lo - eps, diff)
                            self.assertLessEqual(diff, hi + eps)
                        if player == 1:
                            mu = gradient[t:]
                            tilted = forward(perturbed[t:], mu, terminal, s) - forward(
                                layers[t:], mu, terminal, s
                            )
                            self.assertLessEqual(u[t][s] - v, tilted + eps)

    def test_raw_exponential_policy_fails(self):
        # Scores x=1 and 5/6, odds 3^(6x)/729.
        truth = F(3**6, 729 + 3**6)
        deployed = F(3**5, 729 + 3**5)
        self.assertEqual(truth - deployed, F(1, 4))
        self.assertGreater(truth - deployed, F(1, 6))
        self.assertEqual(truth - F(5, 6) * deployed, F(7, 24))

    def test_greedy_execution_can_fail_at_zero_residual(self):
        # At (0,1), lambda=1 and prior 1/4, p(1-p)=p-1/4.
        self.assertEqual(F(1, 2) * (1 - F(1, 2)), F(1, 2) - F(1, 4))
        self.assertGreater(1 - F(1, 2), 0)


class Range(unittest.TestCase):
    def test_signed_cancellation_both_directions(self):
        low, high = (0, F(1, 4)), (F(3, 4), 1)
        for layer, r in (((low, high), -1), ((high, low), 1)):
            score = compare([layer] * 3, [1, r, 0])
            self.assertEqual(score.plain, 2)
            self.assertEqual(score.signed, F(5, 16))
            self.assertEqual(score.weighted, F(11, 16))
            self.assertEqual(
                tuple(y - x for x, y in zip(score.low, score.high, strict=True)),
                (score.signed,) * 2,
            )

    def test_exact_control_with_transient_states(self):
        stopped = ((0,), (0, 1))
        loose = compare([stopped] * 2, [1, 0])
        self.assertEqual(loose.signed, 1)
        self.assertEqual(loose.high[0], loose.low[0])
        self.assertEqual(loose.high[1] - loose.low[1], 1)
        # No action can change the next state in either row.
        fixed = compare([((0, 0), (1, 1))] * 3, [4, 7, 0])
        self.assertEqual(fixed.signed, 0)
        self.assertEqual(fixed.plain, 11)
        with self.assertRaises(ValueError):
            compare([stopped], [])
        with self.assertRaises(ValueError):
            compare([((0, 2), (0, 1))], [1])

    def test_grid_and_equal_width(self):
        choices = list(combinations_with_replacement((0, F(1, 2), 1), 2))
        both = list(product(choices, repeat=2))
        for left, right in product(both, repeat=2):
            layers = [left, right]
            same = all(max(x) - min(x) == max(y) - min(y) for x, y in layers)
            for r in (-1, 1):
                score = compare(layers, [1, r])
                self.assertLessEqual(score.signed, score.weighted)
                self.assertLessEqual(score.weighted, score.plain)
                for a, b in zip(score.low, score.high, strict=True):
                    self.assertLessEqual(b - a, score.signed)
                    if same:
                        self.assertEqual(b - a, score.signed)

    def test_unequal_action_counts_and_ragged_scans(self):
        self.assertEqual(shape(((0, F(1, 4), F(1, 2)), (F(3, 4),))), (F(1, 4), F(1, 2)))
        for n in range(34):
            maps = [(i % 3 - 1, F((-1) ** i, 2)) for i in range(n)]
            state = F(1, 8)
            expected = []
            for a, b in reversed(maps):
                expected.append(state)
                state = a + b * state
            self.assertEqual(suffix(maps, F(1, 8)), expected[::-1])


if __name__ == "__main__":
    unittest.main()
