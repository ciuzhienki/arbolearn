"""Exhaustive checks using complete proposal streams and independent tickets."""

import itertools as it
import math
import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

from moments import laws, step
from update import ends, share

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "race"))
from batch import Attempt, prepare, reduce_packet


def first(packet, values):
    return reduce_packet(packet, values)


def score(answer, p):
    weights, left = answer
    total = left + sum(w for _, w in weights)
    if abs(total - 1) > 1e-12:
        raise ArithmeticError("wrong total")
    return sum(w for i, w in weights if i) + p * left, left


def enumerate_labels(lengths, b, p, values):
    """Fixed rewards given the sampled action. Branch on the actual algorithm."""
    total = {name: [0.0] * 6 for name in ("First", "Ends", "Share")}
    for tape in it.product(range(len(lengths)), repeat=b + 1):
        weight = math.prod(lengths[k] for k in tape)
        if not weight:
            continue
        trial = prepare(it.count().__next__, iter(tape).__next__, b)
        for proposals in it.product((0, 1), repeat=len(trial.attempts)):
            mass = weight * math.prod(p if z else 1 - p for z in proposals)
            packet = prepare(iter(proposals).__next__, iter(tape).__next__, b)
            raw = tuple(values[i] for i in packet.rows())

            def add(name, target, w, tickets=0, *, labels=proposals, mass=mass):
                value, left = score(target, p)
                row = total[name]
                work = len(labels) + int(left > 0)
                for j, x in enumerate(
                    (1, value, value * value, left * left, work, tickets)
                ):
                    row[j] += float(mass * w * x)

            add("First", first(packet, raw), 1)
            add("Ends", ends(packet.attempts, raw), 1)
            choices = []
            for part in packet.attempts:
                u = values[part.action] ** part.count
                if 0 < u < 1:
                    choices.append(((0, u), (u, 1 - u)))
            for bits in it.product(*choices):
                picks = iter([u for u, _ in bits])
                outcome = share(packet.attempts, raw, picks.__next__)
                add("Share", outcome, math.prod(z for _, z in bits), len(bits))
    return total


class Reuse(unittest.TestCase):
    def test_full_laws(self):
        p = F(1, 3)
        lengths = (F(1, 4), F(1, 2), F(1, 4))

        def factors(k):
            def value(v):
                w = v**k
                return w, w * w, int(w == 1), int(0 < w < 1)

            return step(p, *(value(v) for v in values))

        for values in ((F(0), F(1)), (F(1, 4), F(2, 3))):
            cases = laws(p, (*lengths, 0), [None, *map(factors, range(1, 4))])
            for b, (_, result) in enumerate(cases):
                exact = enumerate_labels(lengths, b, p, values)
                for name, y in result.items():
                    for expected, seen in zip(
                        (1, y.mean, y.second, y.terminal, y.draws, y.uniforms),
                        exact[name],
                        strict=True,
                    ):
                        self.assertAlmostEqual(
                            float(expected),
                            float(seen),
                            places=11,
                            msg=(name, b, values),
                        )

    def test_permutation(self):
        attempts = (Attempt(1, 1), Attempt(0, 1), Attempt(1, 1))
        equal = []
        for order in it.permutations(attempts):
            for tail in ((), (Attempt(0, 0),)):
                end = ends(order + tail, [1, 1, 1])
                same = share(order + tail, [1, 1, 1], self.fail)
                self.assertAlmostEqual(score(same, 0.1)[0], 2 / 3)
                equal.append(score(end, 0.1)[0])
        self.assertAlmostEqual(sum(equal) / len(equal), 2 / 3)
        self.assertEqual(set(equal), {0.5, 1})

    def test_zero_and_sorting_change_the_mean(self):
        # B=1. A prior draw has reward 0 or 1 with equal probability.
        # K is equally likely to be 0 or 1. After K=1, only zero or an overrun can follow.
        results = []
        for put_zero_first in (False, True):
            hits = []
            for lengths in it.product((0, 1), repeat=2):
                for actions in it.product((0, 1), repeat=2):
                    packet = prepare(iter(actions).__next__, iter(lengths).__next__, 1)
                    score1 = score(first(packet, packet.rows()), 0.5)[0]
                    if put_zero_first and lengths == (1, 0):
                        score1 = actions[1]
                    hits.append(score1)
            results.append(sum(hits) / len(hits))
        self.assertEqual(results, [5 / 8, 9 / 16])
        # Sorting two independent K=1 offers favors the higher success probability.
        means = []
        for high_first in (False, True):
            hits = []
            for proposals in it.product((0, 1), repeat=2):
                seq = sorted(proposals, reverse=True) if high_first else proposals
                packet = prepare(iter(seq).__next__, lambda: 1, 2)
                x = [(1 + i) / 3 for i in packet.rows()]
                hits.append(score(first(packet, x), 0.5)[0])
            means.append(sum(hits) / len(hits))
        self.assertGreater(means[1], means[0])

    def test_invalid(self):
        for lengths, returns in (
            ([0, 1], [1]),
            ([1], [math.nan]),
            ([-1], []),
            ([2], [1]),
            ([], [None]),
        ):
            with self.assertRaises(ValueError):
                ends([Attempt(0, k) for k in lengths], returns)
        with self.assertRaises(ValueError):
            share([Attempt(1, 1)], [0.5], lambda: 1)


if __name__ == "__main__":
    unittest.main()
