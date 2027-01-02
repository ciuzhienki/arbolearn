"""Enumerate complete finite packets independently of the moment recurrence."""

import itertools as it
import math
import unittest
from fractions import Fraction as F

import compare as c
import dispersion as d
from batch import length_sampler, prepare, reduce_packet, sequential
from law import tilt


def exhaustive(lengths, cap, second, rewards):
    """Integrate all reported weights, including a random last proposal."""
    prior = (1 - second, second)
    labels = range(2)
    choices = [k for k, v in enumerate(lengths) if v]
    out = [0] * 6
    for stream in it.product(choices, repeat=cap + 1):
        probability = math.prod(lengths[k] for k in stream)
        template = prepare(it.count().__next__, iter(stream).__next__, cap)
        for actions in it.product(labels, repeat=len(template.attempts)):
            weight = probability * math.prod(prior[i] for i in actions)
            p = prepare(iter(actions).__next__, iter(stream).__next__, cap)
            for result in it.product(*(rewards[i] for i in p.rows())):
                returns = [v for v, _ in result]
                mass = weight * math.prod(w for _, w in result)
                pairs, left = reduce_packet(p, returns)
                fixed = sum(w for i, w in pairs if i)
                value = fixed + left * second
                sampled = sum(a * (fixed + i * left) ** 2 for i, a in enumerate(prior))
                for j, z in enumerate((1, value, value**2, left**2, left > 0, sampled)):
                    out[j] += mass * z
    return out


class LabelTest(unittest.TestCase):
    def test_rational_packets(self):
        p = F(1, 3)
        lengths = (F(1, 4), F(1, 2), F(1, 4))
        # Even the noisy label can have a non-extreme return.
        a = ((F(1, 3), F(1, 2)), (1, F(1, 2)))
        b = ((0, F(1, 2)), (F(1, 2), F(1, 2)))

        def factors(k):
            return tuple(
                (
                    sum(x * v for x, v in law) ** k,
                    sum(x**2 * v for x, v in law) ** k,
                    sum(v for x, v in law if x == 1) ** k,
                )
                for law in (a, b)
            )

        for cap in range(4):
            source = (lengths + (0,) * cap)[: cap + 1]
            result = d.table(p, source, factors)[-1]
            total, *moments, sampled = exhaustive(lengths, cap, p, (a, b))
            self.assertEqual(total, 1)
            self.assertEqual(d.Target(*moments), result)
            self.assertEqual(
                result.second + p * (1 - p) * result.residual_square, sampled
            )
            self.assertAlmostEqual(result.errors(0, p)[3] ** 2, float(sampled))

    def test_label_request_is_not_an_action_request(self):
        # A constant 1/2 has positive residual for every nonempty group.
        # The chance of a positive residual differs from its expected mass.
        case = c.Case("only B", 1.0, (0.0, 0.5), True)
        rate = 2
        result = d.packets(case, rate, 1)
        single = result["Single"][1]
        self.assertEqual(single.residual_positive, 1)
        self.assertAlmostEqual(single.residual_square, (1 - math.exp(-1)) ** 2)
        batch = result["Batch"][1]
        zero = math.exp(-rate)
        self.assertAlmostEqual(batch.residual_positive, 1 - zero - rate * zero**2)
        self.assertEqual(len(result["Single"]), 2)
        self.assertEqual(d.packets(case, 0, 0)["Batch"][0].residual_positive, 0)
        self.assertEqual(d.packets(case, 0, 0)["Single"][0].residual_positive, 1)

    def test_sequential_first_failure(self):
        seen = []

        def score(label):
            seen.append(label)
            return 0.75

        action, calls, prior = sequential(
            iter("ABC").__next__,
            iter((3, 2)).__next__,
            score,
            iter((0.75, 0, 0.3)).__next__,
            3,
        )
        self.assertEqual((action, calls, prior, seen), ("B", 3, False, ["A", "B", "B"]))
        hit = sequential(iter("AC").__next__, lambda: 4, score, lambda: 0, 3)
        self.assertEqual(hit, ("C", 3, True))

    def test_arrivals(self):
        class Source:
            def __init__(self):
                self.tape = iter((0.25, 0.25, 0.5, 0.75))

            def random(self):
                return next(self.tape)

        rng = Source()
        self.assertEqual(length_sampler(0, rng)(), 0)
        draw = length_sampler(1, rng)
        self.assertEqual((draw(), draw()), (2, 0))
        self.assertRaises(ValueError, length_sampler, math.inf, rng)

    def test_split_and_single(self):
        case = c.Case("Tied", 0.5, (0.5, 0.5), True)
        y = d.split(case, 8, 2)
        self.assertAlmostEqual(y.mean, 0.5)
        self.assertAlmostEqual(y.errors(0.5, 0.5)[3], 0.5 - 1 / (1 + math.exp(4)))
        self.assertRaises(ValueError, d.split, case, 8, 3)
        noisy = c.Case("Noise", 0.5, (3 / 8, 0.5), True)
        self.assertLess(c.single(noisy, 8, 32)[0], 0.05)
        self.assertGreater(tilt(noisy.prior, noisy.q, 8)[1], 0.73)

    def test_return_order(self):
        for b in (0, 1, 16, 64):
            for rate in c.RATES:
                batch, short = c.continuous(rate, b)
                self.assertLessEqual(0.5, batch[1] + 1e-12)
                self.assertLessEqual(batch[1], short[1] + 1e-12)
                self.assertLessEqual(short[1], batch[2] + 1e-12)


if __name__ == "__main__":
    unittest.main()
