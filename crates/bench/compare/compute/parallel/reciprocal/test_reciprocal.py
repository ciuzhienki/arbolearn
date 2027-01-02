"""Exhaust coin histories and check analytical identities without simulated data."""

import unittest
from fractions import Fraction as F
from itertools import product

from bounds import (
    binary_step,
    bounds,
    capped,
    cost_interval,
    gate_tail,
    plugin,
    stopping,
)
from draw import binary, lazy


class Split(Exception):
    """Two unexplored outcomes of one exact input coin."""


def enumerate_paths(sampler, p, q, cap):
    work = [((), F(1))]
    answer = [F(0)] * len(p)
    cost = F(0)
    while work:
        path, mass = work.pop()
        tape = iter(path)
        queries = 0

        def coin(w, tape=tape):
            assert 0 <= w <= 1
            if w in (0, 1):
                return bool(w)
            bit = next(tape, None)
            if bit is None:
                raise Split(w)
            return bit

        def prior():
            nonlocal queries
            queries += 1
            remaining = F(1)
            for j, w in enumerate(p):
                if coin(w / remaining):
                    return j
                remaining -= w
            raise AssertionError("bad prior")

        def reward(j):
            nonlocal queries
            queries += 1
            return q[j]

        try:
            result = sampler(prior, reward, coin)
        except Split as event:
            prob = event.args[0]
            work.append((path + (True,), mass * prob))
            work.append((path + (False,), mass * (1 - prob)))
        else:
            assert next(tape, None) is None and queries <= cap
            answer[result] += mass
            cost += queries * mass
    assert sum(answer) == 1
    return tuple(answer), cost


class Checks(unittest.TestCase):
    def test_multiaction_normalization(self):
        x = (F(1, 2), F(1, 3), F(1, 6))
        q = (F(1), F(1, 4), F(0))
        t = F(2)
        value = sum(a * b for a, b in zip(x, q))
        p = tuple(y * (t + value - r) / t for y, r in zip(x, q))
        self.assertEqual(sum(p), 1)
        branch = [F(0)] * 3
        for i, j in product(range(3), repeat=2):
            branch[i] += x[i] * x[j] * q[i]
            branch[j] += x[i] * x[j] * (1 - q[i])
        self.assertEqual(tuple((t * a + b) / (1 + t) for a, b in zip(p, branch)), x)
        law, risk, _ = capped(t, p, q, 10)
        self.assertLessEqual(sum(abs(y - v) for y, v in zip(law, x)) / 2, risk)
        self.assertLessEqual(risk, gate_tail(t, 10))

    def test_gate_cap(self):
        p = (F(1, 4), F(1, 3), F(5, 12))
        for t, cap, q in product(
            (F(1, 2), F(1), F(3, 2)), range(4), [(0, 0, 0), (1, F(1, 3), 0)]
        ):
            law, risk, expected = capped(t, p, q, cap)

            def sample(prior, reward, coin, t=t, cap=cap):
                return lazy(t, prior, reward, coin, gates=cap)

            got = enumerate_paths(sample, p, q, 2 * cap + 1)
            self.assertEqual(got, (law, expected))
            self.assertLessEqual(risk, gate_tail(t, cap))
            if not any(q):
                self.assertEqual(risk, gate_tail(t, cap))
                self.assertEqual(law, p)

    def test_gate_reduction(self):
        p = (F(1, 3), F(2, 3))
        for t, depth, q in product(
            (F(1, 4), F(2)), range(3), [(0, 1), (1, 0), (F(1, 3), F(1, 2))]
        ):
            lo, hi, _, cost = bounds(t, p[1], q[1] - q[0], depth)

            def sample(prior, reward, coin, t=t, depth=depth):
                return binary(t, prior, reward, coin, layers=depth)

            prob, expected = enumerate_paths(sample, p, q, 2**depth - 1)
            self.assertEqual(prob[1], (lo + hi) / 2)
            self.assertEqual(expected, cost)

    def test_pruned_frontier(self):
        # Deterministic OR gates. Failed leaves on one side can disappear.
        p = (F(1, 2), F(1, 2))
        lo, hi, active, cost = bounds(F(1, 2), p[1], 1, 3)
        prob, expected = enumerate_paths(
            lambda a, r, c: binary(F(1, 2), a, r, c, layers=3), p, (0, 1), 7
        )
        self.assertEqual(prob[1], (lo + hi) / 2)
        self.assertEqual(expected, cost)
        self.assertEqual(active + cost, bounds(F(1, 2), p[1], 1, 4)[-1])

    def test_coupling_bound(self):
        for t, p, delta in product(
            (F(1, 4), F(1), F(3)), (F(1, 9), F(2, 3)), (-1, 0, 1)
        ):
            lo, hi, _, partial = bounds(t, p, delta, 6)
            self.assertGreaterEqual(binary_step(t, p, delta, lo), lo)
            self.assertLessEqual(binary_step(t, p, delta, hi), hi)
            lower, upper = cost_interval(t, p, delta, depth=128)
            self.assertTrue(partial < lower <= upper)
            self.assertLess(upper - lower, F(1, 100000))

    def test_uncapped_tapes(self):
        # After a failed reward, Lazy visits the second child and resumes a pending test. The OR gate uses two leaves.
        for sampler, t, bits, biases in [
            (lazy, F(1), [1, 1, 0, 0, 0, 1], [2, 2, 2, 1, 2, 3]),
            (binary, F(1, 2), [1, 1, 1, 0, 0], None),
        ]:
            expected = (
                [F(z, 4) for z in biases]
                if biases
                else [F(2, 3), F(1, 2), F(3, 4), F(2, 3), F(2, 3)]
            )
            tape = iter(zip(bits, expected, strict=True))
            prior = iter([0, 1])

            def coin(prob, tape=tape):
                result, bias = next(tape)
                self.assertEqual(prob, bias)
                return result

            self.assertEqual(
                sampler(t, prior.__next__, lambda i: F(1 + 2 * i, 4), coin), 1
            )
            self.assertIsNone(next(tape, None))
            self.assertIsNone(next(prior, None))

    def test_lazy_boundary(self):
        x = (F(1, 4), F(3, 4))
        q = (F(1, 4), F(3, 4))
        for t, p, target, error in [
            (2, F(45, 64), (1, F(16, 13), F(8, 13)), 593),
            (1, F(21, 32), (1, F(8, 5), F(8, 5)), 10424),
            (F(1, 2), F(9, 16), (1, 4, 8), 75107),
            (F(1, 4), F(3, 8), (F(7, 12), None, None), 283472),
        ]:
            prior = (1 - p, p)
            self.assertEqual(stopping(t, prior, q, x), target)
            law, risk, _ = capped(t, prior, q, 7)
            self.assertTrue(1 - target[0] <= risk <= gate_tail(t, 7))
            self.assertLessEqual(abs(law[1] - x[1]), risk)
            self.assertEqual(round(abs(law[1] - x[1]) * 10**6), error)
        self.assertEqual(stopping(F(1, 2), x, (F(1, 2),) * 2, x), (1, None, None))
        self.assertEqual(stopping(1, x, (0, 0), x), (1, None, None))
        self.assertEqual(stopping(F(1, 4), x, (1, 1), x), (1, 1, 4))
        with self.assertRaises(ValueError):
            stopping(1, x, q, x)

    def test_degenerate_binary(self):
        for p, d in ((0, 1), (1, -1)):
            with self.assertRaises(ValueError):
                cost_interval(F(1, 2), p, d)
            lo, hi, _, _ = bounds(F(1, 2), p, d, 8)
            self.assertGreater(hi - lo, F(1, 2))
            self.assertEqual(binary_step(F(1, 2), p, d, F(1, 2)), F(1, 2))
            _, _, active, spent = bounds(1, p, d, 6)
            self.assertEqual((active, spent), (1, 6))

    def test_rare_label_coupling(self):
        # In a full zero-return tree with j gates, at least one of the j+1 leaves must switch to the new unit-return label.
        for t in (1, 2, 10):
            x = F(1, 10)
            p = x * (t - 1 + x) / t
            lower = F(0)
            tail = F(1)
            for j in range(16):
                remaining = gate_tail(t, j)
                lower += (tail - remaining) * (1 - (1 - p) ** (j + 1))
                self.assertTrue(lower <= x <= lower + remaining)
                tail = remaining

    def test_unknown_support(self):
        for t in (F(1, 2), F(1), F(2)):
            for i in (2, 10, 50):
                # Invert the high-action probability to approach zero prior.
                x = (1 - t if t < 1 else 0) + F(1, 2**i)
                p = x * (t - 1 + x) / t
                self.assertEqual(binary_step(t, p, 1, x), x)
                if t == 1:
                    self.assertEqual(p, x**2)
                if t > 1:
                    self.assertLess(x / p, t / (t - 1))
        with self.assertRaises(ValueError):
            lazy(F(1, 2), None, None, None)

    def test_table_rounding(self):
        for t, p, calls, four, empirical in [
            (2, F(45, 64), 2038, 2406, 8586),
            (1, F(21, 32), 3368, 15205, 16243),
            (F(1, 2), F(9, 16), 7533, 64890, 32152),
            (F(1, 4), F(3, 8), 30800, 183668, 94377),
        ]:
            x = F(3, 4)
            for endpoint in cost_interval(t, p, F(1, 2)):
                self.assertEqual(round(1000 * endpoint), calls)
            lo, hi, _, _ = bounds(t, p, F(1, 2), 4)
            self.assertEqual(round(10**6 * abs((lo + hi) / 2 - x)), four)
            for endpoint in plugin(t, p, F(3, 4), F(1, 4)):
                self.assertEqual(round(10**6 * abs(endpoint - x)), empirical)
        for endpoint in cost_interval(F(1, 10), F(1, 2), 0):
            self.assertEqual(round(1000 * endpoint), 7940975)

    def test_empirical_bound_with_unseen_label(self):
        t = F(2)
        x = (F(1, 2), F(1, 3), F(1, 6))
        y = (F(1, 4), F(3, 4), F(0))
        q = (F(1), F(1, 4), F(0))
        lam = t + sum(a * b for a, b in zip(x, q))
        p = [a * (lam - b) / t for a, b in zip(x, q)]
        for missing in (F(0), F(1)):
            qhat = (F(1, 2), F(2, 3), missing)
            estimate = t + sum(a * b for a, b in zip(y, qhat))
            phat = [a * (estimate - b) / t for a, b in zip(y, qhat)]
            norm = 0
            for i in range(3):
                u = (t * (p[i] - phat[i]) + y[i] * (q[i] - qhat[i])) / (lam - q[i])
                v = (lam - estimate) * y[i] / (lam - q[i])
                self.assertEqual(u - v, x[i] - y[i])
                norm += abs(u)
            self.assertLessEqual(sum(abs(i - j) for i, j in zip(x, y)) / 2, norm)

    def test_fixed_calls(self):
        t, p = F(1, 4), F(3, 8)
        lo, hi = plugin(t, p, F(3, 4), F(1, 4))
        self.assertTrue(F(655, 1000) < lo < hi < F(656, 1000))
        self.assertEqual(binary_step(t, p, F(1, 2), F(3, 4)), F(3, 4))
        # With one prior sample a posterior restricted to seen actions copies it.
        self.assertEqual(plugin(t, p, F(3, 4), F(1, 4), n=1), (p, p))


if __name__ == "__main__":
    unittest.main()
