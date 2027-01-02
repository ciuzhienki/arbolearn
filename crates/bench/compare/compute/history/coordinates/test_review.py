# usage: python3 -BS test_review.py
"""Synthetic checks independent of the source and record bundles."""

import math
import statistics as st
import struct
import unittest
from collections import Counter
from fractions import Fraction

from coordinates import (
    ARMS,
    GAMMA,
    HIDDEN,
    UNITS,
    backward,
    bits,
    check_maps,
    coordinates,
    floats,
    forward,
    greedy,
    metrics,
    table,
)
from review import contrast
from verify import CHECKS, checkpoint, physical


def prefix():
    return Counter([(200, 8), (150, 4), (-200, 8)])


def record(t, value):
    chunk = bytearray()
    for name, n in enumerate((96, 96, 32, 3)):
        chunk.extend(struct.pack("<QQBQQ", t, 1, name, 1, n))
        chunk.extend(struct.pack("<f", float(value)) * n)
    return chunk.hex()


class Coordinates(unittest.TestCase):
    def test_equivalent_returns(self):
        p = prefix()
        raw = {u: coordinates(p, "C", u) for u in UNITS}
        self.assertEqual(len(set(raw.values())), 1)
        x, y = raw["O"]
        self.assertEqual(
            [r * x + u * y for r, u in p], [Fraction(5, 7), Fraction(4, 7), -1]
        )
        for unit in ("E", "R"):
            self.assertEqual(coordinates(p, "D", unit), coordinates(p, "D", "O"))
        self.assertNotEqual(coordinates(p, "D", "P"), coordinates(p, "D", "O"))
        self.assertNotEqual(coordinates(p, "B", "R"), coordinates(p, "B", "O"))

    def test_degenerate_and_range(self):
        for spec in ([(8, 8)] * 2, [(1, 1), (2, 2)], [(5, 0), (8, 0)]):
            with self.assertRaises(ValueError):
                coordinates(Counter(spec), "C", "O")
        with self.assertRaises(ValueError):
            coordinates(Counter([(0, 8)]), "B", "O")
        self.assertTrue(coordinates(Counter([(8, 8), (8, 1)]), "C", "O"))
        samples = list(prefix()) * 240 + [(880, 8)]
        levels = sorted(set(samples))
        proof = []
        for arm in ARMS:
            x, y = coordinates(prefix(), *arm)
            d = math.lcm(x.denominator, y.denominator)
            proof.append(
                [
                    [int(x * d), int(y * d), d],
                    [[r, u, bits(r * x + u * y)] for r, u in levels],
                ]
            )
        keys, exceeded = check_maps(samples, proof)
        self.assertEqual([i for i, n in enumerate(exceeded) if n == 0], [2, 6])
        self.assertEqual(sum(exceeded), 14)
        self.assertLessEqual(len(physical(keys, "7" * 16, 2)), 27)
        proof[0][1][0][-1] ^= 1
        with self.assertRaises(ValueError):
            check_maps(samples, proof)

    def test_f32_scope(self):
        d = floats([bits(0.95)], 1)[0]
        shift = 1_000_000
        self.assertAlmostEqual(
            shift * (1 - 0.95) - shift * (1 - d), -0.01192092896, places=8
        )
        self.assertEqual(bits(2**25), bits(2**25 + 1))

    def test_policies(self):
        self.assertEqual(greedy((2, 2, 1, 2, 3, 3)), (0, 1))
        for task, gamma in GAMMA.items():
            law = table(task, HIDDEN)
            v, q = backward(law, gamma)
            best = st.fmean(v)
            self.assertAlmostEqual(best, forward(law, gamma, greedy(q)))
            vals = metrics(law, gamma, best, q, [100 * x for x in q], [1, 0, 8])
            self.assertAlmostEqual(vals[2], 0)
            self.assertEqual(vals[3:5], (1, 1))
            self.assertAlmostEqual(vals[5], 0)

    def test_checkpoint(self):
        def line(t, copy):
            field = record(t, t)
            frozen = record(t, copy)
            return f"H {t} {field} {frozen} {field} {field}"

        items = [line(t, t // 14 * 14) for t in CHECKS]
        checkpoint("\n".join(items))
        for t in (14, 15, 98):
            bad = items[:]
            bad[CHECKS.index(t)] = line(t, 1)
            with self.assertRaises(ValueError):
                checkpoint("\n".join(bad))

    def test_paired_thresholds(self):
        zeros = [0.0] * 32
        self.assertEqual(contrast([0.001] * 32, zeros, "worst")[-1], 1)
        self.assertEqual(contrast(zeros, zeros, "worst")[-1], 0)
        self.assertEqual(contrast(zeros, zeros, "O")[-1], 1)
        self.assertEqual(contrast([-0.0025] * 32, zeros, "O")[-1], 0)
        self.assertEqual(contrast([-0.025] + zeros[1:], zeros, "O")[3:5], (1, 1))
        with self.assertRaises(ValueError):
            contrast(zeros[:-1], zeros[:-1], "worst")


if __name__ == "__main__":
    unittest.main()
