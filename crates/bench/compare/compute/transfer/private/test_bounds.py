# usage: python3 -BS test_bounds.py
"""Exact small games and posterior arithmetic for a reporter with one private coin."""

import unittest
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb

BITS = (0, 1)
HALF = F(1, 2)
MOVES = tuple(product(BITS, repeat=4))
# The switch probabilities follow the four pairs (X, B) in lexicographic order.
POLICIES = tuple(product((0, HALF, 1), repeat=4))
PRIORS = (F(0), F(1, 8), F(1, 5), HALF, F(4, 5), F(1))


def correct(a, b):
    return 0, b, a, 0


def estimate(ones, zeros):
    """Use only completed observations at this public cue sequence."""
    a, c = ones + 1, zeros + 1
    n = a + c
    if 6 * comb(n, a) * a**a * c**c >= n**n:
        return correct(0, 0)
    scale = max(a, c)
    return correct(F(c, scale), F(a, scale))


def payoff(x, reports, guesses):
    matches = sum(r == g for r, g in zip(reports, guesses, strict=True))
    truth = sum(r == x for r in reports)
    changes = sum(reports[i] != reports[i - 1] for i in range(1, 4))
    return F(6 * matches + 2 * truth - changes, 32)


@lru_cache(maxsize=2048)
def replay(p, policy):
    """Enumerate paths at a fixed cue sequence, keeping the first guess simultaneous."""
    totals = {}
    for guesses in MOVES:
        values = [0, 0]
        for x, bit, flip in product(BITS, repeat=3):
            chance = policy[2 * x + bit]
            weight = (p if x else 1 - p) * (chance if flip else 1 - chance) * HALF
            reports = (bit, bit, bit, bit ^ flip)
            values[bit] += weight * payoff(x, reports, guesses)
        totals[guesses] = values
    hidden = min(map(sum, totals.values()))
    # After disclosure, allow the three later guesses to depend on the private bit.
    public = min(
        sum(min(v[b] for g, v in totals.items() if g[0] == first) for b in BITS)
        for first in BITS
    )
    return hidden, public, sum(totals[0, 0, 0, 0]), sum(totals[1, 1, 1, 1])


def gain(p, policy):
    """Compute the signed upper bound. For pure corrections the bound is tight."""
    u = p * (policy[2] - policy[3])
    v = (1 - p) * (policy[1] - policy[0])
    return (u + v - 6 * abs(u - v)) * F(1, 64)


def deviation(a, c):
    """Expand the beta density and integrate its lower tail term by term."""
    mean = F(a, a + c)
    total = 0
    normalizer = 0
    for i in range(c):
        coefficient = (-1) ** i * comb(c - 1, i)
        k = a + i
        normalizer += F(coefficient, k)
        total += coefficient * (mean * mean**k / k - mean ** (k + 1) / (k + 1))
    return 2 * total / normalizer


class Bounds(unittest.TestCase):
    def test_all_terminal_changes(self):
        for p, policy in product(PRIORS, POLICIES):
            hidden, public, zero, one = replay(p, policy)
            bound = gain(p, policy)
            reverse = p * policy[3] + (1 - p) * policy[0]
            self.assertEqual(hidden - HALF, bound - reverse / 32)
            self.assertLessEqual(bound, min(p, 1 - p) / 32)
            target = min(p, 1 - p)
            reaches = reverse == 0 and p * policy[2] == (1 - p) * policy[1] == target
            self.assertEqual(hidden - HALF == target / 32, reaches)
            self.assertLessEqual(public, F(21, 64))
            if policy[0] == policy[3] == 0:
                self.assertEqual(hidden, HALF + bound)
                self.assertEqual(hidden, min(zero, one))

    def test_attainable_limits(self):
        for p in PRIORS:
            m = max(p, 1 - p)
            best = correct((1 - p) / m, p / m)
            self.assertEqual(replay(p, best)[0] - HALF, min(p, 1 - p) / 32)
            self.assertEqual(replay(p, correct(0, 0))[:2], (HALF, F(7, 32)))
        self.assertEqual(replay(HALF, correct(1, 1))[:2], (F(33, 64), F(21, 64)))
        # Equal net flows still lose if the policy also switches away from truth.
        reverse = (0, 1, 1, F(3, 4))
        self.assertEqual(gain(F(4, 5), reverse), F(1, 160))
        self.assertEqual(replay(F(4, 5), reverse)[0] - HALF, -F(1, 80))
        hidden, _, _, one = replay(F(4, 5), correct(1, 1))
        self.assertEqual(hidden - HALF, F("-0.040625"))
        self.assertEqual(one - HALF, F("0.071875"))

    def test_fresh_coins(self):
        # Both guesses match equally often at every complete report prefix.
        for i in range(4):
            for prefix in product(BITS, repeat=i):
                paths = [r for r in MOVES if r[:i] == prefix]
                self.assertEqual(2 * sum(r[i] for r in paths), len(paths))
        for x in BITS:
            value = sum(payoff(x, reports, MOVES[0]) for reports in MOVES)
            self.assertEqual(value / 16, F(29, 64))

    def test_odds(self):
        for p in PRIORS[1:-1]:
            for ratio in (F(1, 2), F(5, 7), F(1), F(7, 5), F(2)):
                z = ratio * p / (1 - p + ratio * p)
                m = max(z, 1 - z)
                value = replay(p, correct((1 - z) / m, z / m))[0]
                self.assertEqual(value > HALF, F(5, 7) < ratio < F(7, 5))
                self.assertEqual(value == HALF, ratio in (F(5, 7), F(7, 5)))

    def test_two_regimes(self):
        # The current private bit can influence the move. The table stays fixed.
        for likelihood, policy in product((F(0), F(1, 4), HALF, F(1)), POLICIES):
            total = 0
            for t in (F(4, 5), F(1, 5)):
                one = t * likelihood
                zero = (1 - t) * (1 - likelihood)
                p = one / (one + zero)
                total += (one + zero) * (replay(p, policy)[0] - HALF)
            active = likelihood * sum(policy[2:]) + (1 - likelihood) * sum(policy[:2])
            self.assertLessEqual(total, 0)
            self.assertEqual(total == 0, active == 0)
        for t in (F(5, 12), F(7, 12)):
            self.assertEqual(replay(t, correct(1, 1))[0], HALF)

    def test_two_cues(self):
        # An opponent who sees the cue can exploit imbalances that cancel in total.
        rules = (correct(0, 0), correct(1, 0), correct(0, 1), correct(1, 1), (1,) * 4)
        for first, second in product(rules, repeat=2):
            results = []
            for t in (F(4, 5), F(1, 5)):
                change = u = v = 0
                for cue, rule in ((F(3, 4), first), (F(1, 4), second)):
                    one, zero = t * cue, (1 - t) * (1 - cue)
                    p = one / (one + zero)
                    change += (one + zero) * (replay(p, rule)[0] - HALF)
                    u += one * (rule[2] - rule[3])
                    v += zero * (rule[1] - rule[0])
                bound = (u + v - 6 * abs(u - v)) / 64
                self.assertLessEqual(change, bound)
                if first == correct(1, 0) and second == correct(0, 1):
                    self.assertLess(change, bound)
                results.append(change)
            self.assertEqual(min(results) < 0, any(first + second))

    def test_distinct_priors(self):
        # A small change in probability can move the odds by more than 49/25.
        low, high = F(82, 100), F(9, 10)
        ratio = high * (1 - low) / (low * (1 - high))
        self.assertEqual(ratio, F(81, 41))
        self.assertGreater(ratio, F(49, 25))
        for policy in POLICIES[1:]:
            values = [replay(t, policy)[0] for t in (low, high)]
            self.assertLess(min(values), HALF)

        # For closer odds, correct only on a sequence with likelihoods 1/2 and 1/4.
        for t in (F(2, 5), F(14, 25)):
            one, zero = t / 2, (1 - t) / 4
            p = one / (one + zero)
            # The ratio V/U is 11/12, strictly inside both intervals.
            policy = correct(F(6, 11), 1)
            self.assertGreater((one + zero) * (replay(p, policy)[0] - HALF), 0)

    def test_new_calibration(self):
        for n, error in ((9, F("0.01958144")), (11, F("0.01165420544"))):
            for p in (F(4, 5), F(1, 5)):
                expected = wrong = 0
                # Enumerate every history before deployment, with no current bit.
                for bits in product(BITS, repeat=n):
                    ones = sum(bits)
                    mass = p**ones * (1 - p) ** (n - ones)
                    majority = ones * 2 > n
                    policy = correct(F(1, 3), 1) if majority else correct(1, F(1, 3))
                    delta = replay(p, policy)[0] - HALF
                    if majority == (p > HALF):
                        self.assertEqual(delta, F(1, 960))
                    else:
                        self.assertEqual(delta, -F(53, 960))
                        wrong += mass
                    expected += mass * delta
                self.assertEqual(wrong, error)
                self.assertEqual(expected, (1 - 54 * wrong) / 960)
                self.assertEqual(expected > 0, n == 11)
                if n == 11:
                    self.assertEqual(round(expected, 6), F("0.000386"))
                    self.assertEqual(round(expected / 12, 6), F("0.000032"))

    def test_completed_counts(self):
        for ones, zeros in product(range(15), repeat=2):
            a, c = ones + 1, zeros + 1
            z = F(a, a + c)
            mad = deviation(a, c)
            self.assertEqual(
                mad, 2 * z * (1 - z) * comb(a + c, a) * z**a * (1 - z) ** c
            )
            improvement = 2 * z * (1 - z) - 6 * mad
            choice = estimate(ones, zeros)
            self.assertEqual(choice != correct(0, 0), improvement > 0)
            self.assertEqual(F(0), z * choice[2] - (1 - z) * choice[1])
        self.assertEqual(estimate(10, 10), correct(0, 0))
        self.assertEqual(estimate(11, 11), correct(1, 1))


if __name__ == "__main__":
    unittest.main()
