# usage: python3 -BS test_review.py
"""Hand calculations and exhaustive strategy checks without experiment data."""

import unittest
from collections import defaultdict
from fractions import Fraction
from itertools import product

from review import ERROR, crossing, pair, upper

from game import COIN, FRESH, KEYS, Past, response, score

TRUTH = tuple(64 * x for _, x, _, _ in KEYS)


def enumerate_guesses():
    """Enumerate all pure responses when X is biased and the cues are fair."""
    events = []
    for x in (0, 1):
        for c in range(8):
            slots = sum(1 << ((1 << t) - 1 + (c >> (3 - t))) for t in range(4))
            events.append((4 if x else 1, slots if x else 0, slots))
    best = 1
    for policy in range(32768):
        matches = sum(
            mass * (4 - ((policy ^ report) & slots).bit_count())
            for mass, report, slots in events
        )
        best = min(best, 0.25 + 0.75 * matches / (40 * 4))
    return best


def brute(votes):
    """Enumerate whole games under independent true and historical distributions."""
    table = dict(zip(KEYS, votes, strict=True))
    masses = defaultdict(lambda: [Fraction(0)] * 6)
    direct = Fraction(0)
    for x, c, r in product(
        range(2), product(range(2), repeat=3), product(range(2), repeat=4)
    ):
        probability = Fraction(1)
        mask = cues = 0
        for i, b in enumerate(r):
            chance = table[i, x, cues, mask]
            probability *= Fraction(chance if b else 64 - chance, 64)
            mask = 2 * mask + b
            if i < 3:
                cues = 2 * cues + c[i]
        actual = probability * Fraction(7 if x else 3, 10)
        history = probability * Fraction(2 if x else 5, 7)
        for bit in c:
            actual *= Fraction(13 if bit == x else 7, 20)
            history *= Fraction(9 if bit == x else 8, 17)
        for i, b in enumerate(r):
            slot = masses[c[:i]]
            slot[b] += actual
            slot[2 + b] += history
            slot[4] += history * (2 * x - 1)
            slot[5] += actual * (2 * x - 1)
            direct += actual * (2 * (x == b) - (i > 0 and r[i - 1] != b))
    out = [direct] * 6
    for c, (a, b, y, z, prior, true) in masses.items():
        vote = sum(c) * 2 - len(c)
        p = Fraction(3, 4) if vote == 0 else Fraction(vote > 0)
        chances = (
            p,
            *(
                Fraction(1, 2) if d == 0 else Fraction(d > 0)
                for d in (prior, -prior, y - z, -true, a - b)
            ),
        )
        for j, w in enumerate(chances):
            out[j] += 6 * (w * b + (1 - w) * a)
    return tuple(float(v / 32) for v in out)


class Responses(unittest.TestCase):
    def test_invalid_probabilities(self):
        for level in (-1, 65):
            with self.assertRaises(ValueError):
                response((level,) * 170, Past().forecast())
        for forecast in ((0, 0, 1, 2), (3, 2, 0, 1), (0, 1, -1, 1)):
            with self.assertRaises(ValueError):
                response(COIN, forecast)

    def test_all_information_sets(self):
        weights = tuple((19 * k + 1) % 65 for k in range(170))
        actual = score(response(weights, (2, 7, 9, 17)), 70, 75, 65)
        self.assertEqual(actual, brute(weights))

    def test_uncertainty_and_crossings(self):
        self.assertAlmostEqual((1 - upper(0)) ** 384, ERROR)
        self.assertEqual(crossing(1, -1), 0.5)
        self.assertEqual(crossing(-1, -2), "none")
        self.assertEqual(crossing(0, 0), "all")
        values = [0.0] * 6144
        values[0] = -0.04
        values[1] = 0.04
        mean, _, risk = pair((), values, [0.0] * 6144)
        self.assertEqual(mean, 0.0)
        self.assertEqual(risk.split("\t")[:2], ["1", "0"])

    def test_reporter_privacy(self):
        cold = Past().forecast()
        value = score(response(TRUTH, cold), 80, 50, 50)
        self.assertEqual(value, (0.625, 0.625, 0.625, 0.625, 0.4, 0.4))
        self.assertEqual(value[-1], enumerate_guesses())
        self.assertGreater(value[-1], 0.25)

    def test_public_evidence(self):
        result = score(response(TRUTH, Past().forecast()), 50, 50, 100)
        self.assertEqual(result, (0.90625, 0.625, 0.625, 0.625, 0.34375, 0.34375))
        constant = (64,) * 170
        self.assertEqual(
            score(response(constant, Past().forecast()), 75, 50, 50),
            (0.5625, 0.5625, 0.5625, 0.1875, 0.1875, 0.1875),
        )

    def test_fair_private_coin(self):
        for v, y in ((COIN, 0.5), (FRESH, 29 / 64)):
            for p in (0, 15, 80, 100):
                self.assertEqual(
                    score(response(v, (4, 10, 8, 26)), p, 75, 65), (y,) * 6
                )

    def test_learning_from_the_guessers_own_award(self):
        past = Past()
        past.observe(0, False, 7)
        past.observe(1, True, 6)
        self.assertEqual(past.forecast(), (3, 4, 6, 8))
        fitted = score(response(TRUTH, past.forecast()), 80, 50, 50)
        self.assertLess(fitted[3], 0.625)
        self.assertEqual(fitted[2], fitted[3])
        self.assertEqual(fitted[4], fitted[5])


if __name__ == "__main__":
    unittest.main()
