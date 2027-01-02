"""Compare the cost recurrences to finite enumeration of actual proposal streams."""

import itertools as it
import math
import unittest
from fractions import Fraction as F

from batch import Attempt, Packet, prepare, reduce_packet, sample_target, sequential
from law import law, moments, poisson, tilt

P = (F(1, 4), F(1, 4), F(1, 2))
Q = (F(0), F(1, 2), F(3, 4))


def streams(lengths, cap, prefix=()):
    if len(prefix) == cap + 1:
        yield prefix
        return
    for k, p in enumerate(lengths):
        if p:
            yield from streams(lengths, cap, prefix + (k,))


def enumerate_packets(p, q, lengths, cap):
    """Build every stopping prefix and weight its outputs after reduction."""
    mass = [0] * len(p)
    fallback = calls = probability = 0
    consulted = proposals = draws = 0
    for stream in streams(lengths, cap):
        lp = math.prod(lengths[k] for k in stream)
        counts = iter(stream)
        packet = prepare(it.count().__next__, counts.__next__, cap)
        draws += lp * (len(stream) - len(tuple(counts)))
        proposals += lp * len(packet.attempts)
        calls += lp * len(tuple(packet.rows()))
        for labels in it.product(range(len(p)), repeat=len(packet.attempts)):
            weight = lp * math.prod(p[a] for a in labels)
            probability += weight
            single = prepare(iter(labels).__next__, iter(stream).__next__, cap)
            hits, skip = reduce_packet(single, (q[a] for a in single.rows()))
            live = 1
            for (a, w), trial in zip(hits, single.attempts, strict=True):
                consulted += weight * live * trial.count
                mass[a] += weight * w
                live -= w
            fallback += weight * skip
            proposals += weight * skip
    assert probability == 1
    return (
        tuple(v + fallback * a for v, a in zip(mass, p, strict=True)),
        fallback,
        calls,
        consulted,
        proposals,
        draws,
    )


def enumerate_retries(p, q, lengths, cap):
    """Enumerate the sequential driver using a branching input oracle."""
    mass = [0] * len(p)
    fallback = calls = probability = 0

    draws = proposals = 0

    def solve(prefix, weight):
        nonlocal calls, fallback, probability, draws, proposals
        lengths_used = actions_used = 0
        trail = iter(prefix)

        class NeedDraw(Exception):
            pass

        def draw(options):
            try:
                return next(trail)
            except StopIteration:
                raise NeedDraw(options) from None

        def action_draw():
            nonlocal actions_used
            actions_used += 1
            return draw(enumerate(p))

        def length_draw():
            nonlocal lengths_used
            lengths_used += 1
            return draw(enumerate(lengths))

        try:
            action, cost, prior = sequential(
                action_draw,
                length_draw,
                lambda a: draw(enumerate((1 - q[a], q[a]))),
                lambda: F(1, 2),
                cap,
            )
        except NeedDraw as need:
            for outcome, prob in need.args[0]:
                if prob:
                    solve((*prefix, outcome), weight * prob)
            return
        probability += weight
        mass[action] += weight
        calls += cost * weight
        fallback += weight * prior
        proposals += weight * actions_used
        draws += weight * lengths_used

    solve((), 1)
    assert probability == 1
    return tuple(mass), fallback, calls, calls, proposals, draws


class Check(unittest.TestCase):
    def test_finite_streams(self):
        for lengths in ((F(1, 2), F(1, 3), F(1, 6)), (0, F(1, 3), 0, F(2, 3))):
            for cap in range(4):
                pmf = (lengths + (0,) * cap)[: cap + 1]
                m = moments(P, Q, cap)
                for short, oracle in enumerate((enumerate_packets, enumerate_retries)):
                    calc = law(pmf, m, sequential=bool(short))
                    observed = oracle(P, Q, lengths, cap)
                    self.assertEqual(
                        (
                            calc.policy(P, Q),
                            calc.fallback,
                            calc.calls,
                            calc.consulted,
                            calc.proposals,
                            calc.lengths,
                        ),
                        observed,
                    )

    def test_split_an_action(self):
        q = (0.1, 0.9)
        p = (0.5, 0.5)
        more = (0.25, 0.25, 0.5)
        for short in (False, True):
            algo = law(poisson(2, 16), moments(p, q, 16), sequential=short)
            self.assertEqual(algo.policy(more, (q[0], *q))[-1], algo.policy(p, q)[-1])
            self.assertAlmostEqual(sum(algo.policy(more, (q[0], *q))), 1)

    def test_every_upper_set(self):
        p = (1 / 4, 1 / 4, 1 / 8, 3 / 8)
        q = (0.0, 0.25, 0.75, 1.0)
        for rate in (0, 0.125, 2, 8, 16):
            goal = tilt(p, q, rate)
            prev = [p, p]
            for b in range(32):
                for short in (False, True):
                    algo = law(poisson(rate, b), moments(p, q, b), sequential=short)
                    now = algo.policy(p, q)
                    variation = 0.5 * sum(
                        abs(x - y) for x, y in zip(now, goal, strict=True)
                    )
                    self.assertLessEqual(variation, algo.fallback + 1e-13)
                    self.assertLessEqual(algo.calls, b + 1e-13)
                    self.assertLessEqual(algo.consulted, algo.calls + 1e-12)
                    self.assertLessEqual(algo.lengths, b + 1 + 1e-12)
                    self.assertLessEqual(algo.proposals, b + 1 + 1e-12)
                    for i in range(1, len(p)):
                        self.assertGreaterEqual(
                            sum(now[i:]) + 1e-13, sum(prev[short][i:])
                        )
                        self.assertGreaterEqual(sum(now[i:]) + 1e-13, sum(prev[0][i:]))
                        self.assertLessEqual(sum(now[i:]), sum(goal[i:]) + 1e-13)
                    prev[short] = now

    def test_conditional_targets(self):
        packet = Packet((Attempt("A", 2), Attempt("B", 1)), 3)
        z = F(1, 2)
        raw = [z, z, F(3, 4)]
        hits, fallback = reduce_packet(packet, raw)
        self.assertEqual(hits, (("A", F(1, 4)), ("B", F(9, 16))))
        self.assertEqual(fallback, F(3, 16))
        answers = [
            sample_target((hits, fallback), lambda: "C", F(i, 16)) for i in range(16)
        ]
        self.assertEqual(answers, ["A"] * 4 + ["B"] * 9 + ["C"] * 3)
        # Integrate the ticket decisions on each row, including a late rejection.
        direct = []
        for row in it.product(range(4), repeat=3):
            ok = [F(x, 4) < v for x, v in zip(row, raw, strict=True)]
            direct.append("A" if all(ok[:2]) else ("B" if ok[2] else "C"))
        for name in "ABC":
            self.assertEqual(direct.count(name), 4 * answers.count(name))

    def test_zero_length_at_boundary(self):
        packet = prepare(iter("ab").__next__, iter((2, 0)).__next__, 2)
        self.assertEqual(tuple(packet.rows()), ("a", "a"))
        entries, rest = reduce_packet(packet, [0, 1])
        self.assertEqual(entries, (("a", 0), ("b", 1)))
        self.assertEqual(rest, 0)

    def test_invalid(self):
        for k in (-1, True, math.nan):
            with self.assertRaises(ValueError):
                prepare(lambda: 0, iter([k]).__next__, 0)
        packet = Packet((Attempt(0, 1),), 1)
        for values in ([], [1, 1], [math.nan], [-0.1], [1.01]):
            with self.assertRaises(ValueError):
                reduce_packet(packet, values)
        with self.assertRaises(ValueError):
            reduce_packet(Packet((Attempt(0, 0), Attempt(1, 0)), 0), [])


if __name__ == "__main__":
    unittest.main()
