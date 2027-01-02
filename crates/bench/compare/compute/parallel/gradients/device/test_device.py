"""Independent offline checks of the estimator, packed inputs, and fallback."""

import math
import random
import unittest
from dataclasses import replace
from itertools import permutations

from native import Batch, compare
from packets import (
    CAP,
    HIGH,
    LOW,
    STRIDE,
    WIDTH,
    K,
    boundaries,
    pack,
    quadrature,
    recover,
    reference,
    stress,
    survival,
    synthetic,
)


class Integrals(unittest.TestCase):
    def test_prefix_average(self):
        for f in ((), (0.0,), (1.0, 0.4, 1.0), (0.3, 0.7, 0.0, 0.3, 0.1)):
            products = []
            for ordering in permutations(f):
                for j in range(len(f) + 1):
                    products.append(math.prod(ordering[:j]))
            self.assertAlmostEqual(survival(f), math.fsum(products) / len(products))

    def test_polynomial_degree(self):
        data = quadrature()
        for n in range(1, CAP // 2 + 1):
            start = n * (n - 1)
            nodes = [data[i : i + 2] for i in range(start, start + n * 2, 2)]
            for power in range(2 * n):
                val = math.fsum(w * x**power for x, w in nodes)
                self.assertAlmostEqual(val, 1 / (power + 1), delta=2e-14)

    def test_extra_quadrature_nodes(self):
        data = quadrature(True)
        self.assertEqual(data[: 32 * 33], quadrature())
        for n in (33, 64, 127):
            at = n * (n - 1)
            for power in (0, n, 2 * n - 1):
                actual = math.fsum(
                    data[t + 1] * data[t] ** power for t in range(at, at + 2 * n, 2)
                )
                self.assertAlmostEqual(actual, 1 / (power + 1), delta=1e-13)


class Requests(unittest.TestCase):
    def test_pooling_preserves_positions_and_size(self):
        rows = list(boundaries())
        self.assertEqual(Batch(rows, True).indices, [0, 1, 3])
        self.assertEqual(Batch(rows, False).indices, [0])
        with self.assertRaisesRegex(ValueError, "long"):
            pack(rows[2], True)
        long = stress()[1]
        data = pack(long, True)
        self.assertEqual(len(data), STRIDE)
        self.assertEqual(recover(data, True), long.lists)
        start = STRIDE - K * CAP
        data[start], data[start + 1] = data[start + 1], data[start]
        self.assertNotEqual(recover(data, True), long.lists)

    def test_dispatch(self):
        signed, long, shared, high, low, wide = stress()
        self.assertLess(reference(signed)[0][0], 0)
        self.assertEqual(reference(shared), ([1.0, 0.0], [-127 / 128, -0.234375]))
        self.assertEqual(high.answers[0][0], HIGH)
        self.assertEqual(low.answers[0][0], LOW)
        result = reference(long)
        s = LOW / HIGH
        self.assertAlmostEqual(result[0][0], (1 - s / 4 + 9 / (3 + s)) / 4)
        self.assertAlmostEqual(result[0][-1], (1 + 3 * (3 - s) / (3 + s)) / 4)
        batch = Batch([long])
        self.assertEqual(batch.count, 0)
        self.assertEqual(batch.unpack(batch.poison(), True), [result[1]])
        self.assertEqual(compare(batch, [result], batch.poison(), False), [0, 0, 0])
        with self.assertRaisesRegex(ValueError, "long"):
            pack(long)
        self.assertEqual(len(pack(wide)), STRIDE)

    def test_invalid(self):
        r = stress()[0]
        for args in [
            {"prior": (1, 0, 1)},
            {"lists": ((), *r.lists[1:])},
            {"lists": ((1, True), *r.lists[1:])},
            {"lists": ((5,), *r.lists[1:])},
            {"answers": {0: (LOW, 0)}},
            {"answers": {**r.answers, 2: (HIGH, 0)}},
            {"answers": {**r.answers, 0: (HIGH + 1, 0)}},
            {"answers": {**r.answers, 1: (LOW, 10**9 + 1)}},
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                Batch([replace(r, **args)])

    def test_no_hidden_answers(self):
        rng = random.Random(71931)
        for i in range(3):
            r = synthetic(rng, i)
            data = pack(r)
            for j in range(WIDTH):
                self.assertEqual(data[3 + WIDTH + j] < 0, j not in r.answers)
            start = 3 + 3 * WIDTH
            self.assertEqual(
                data[start : start + len(r.answers)].tolist(), sorted(r.answers)
            )
            for col in range(3):
                at = start + col * CAP * K
                self.assertTrue(
                    all(map(math.isnan, data[at + len(r.answers) : at + K * CAP]))
                )
            target, _ = reference(r)
            self.assertAlmostEqual(math.fsum(target[:-1]), 1.0)

    def test_unwritten_or_corrupted(self):
        p = stress()[0]
        batch = Batch([p])
        answer = [reference(p)]
        out = batch.poison()
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            compare(batch, answer, out, False)
        for j, x in enumerate(answer[0][0][:-1]):
            out[j] = x
        out[-1] = answer[0][0][-1] + 1e-7
        with self.assertRaisesRegex(ValueError, "reference error"):
            compare(batch, answer, out, False)
        out[7] = 1.0
        with self.assertRaisesRegex(ValueError, "padding"):
            compare(batch, answer, out, False)


if __name__ == "__main__":
    unittest.main()
