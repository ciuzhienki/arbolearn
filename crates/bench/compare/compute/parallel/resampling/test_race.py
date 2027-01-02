"""Exact offline laws for tiny frozen panels. No sampled records."""

import unittest
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import permutations, product
from math import perm, prod
from statistics import mean

from race import Batch, Incomplete, attempt, proposals, select

PANEL = (Q(3, 4), Q(1, 4))


@cache
def transitions(rates, width, distinct):
    """Enumerate proposed labels and accepted subsets independently of race.py."""
    m = len(rates)
    if distinct:
        labels = permutations(range(m), width)
        count = perm(m, width)
    else:
        labels = product(range(m), repeat=width)
        count = m**width
    result = defaultdict(int)
    for row in labels:
        for mask in product((False, True), repeat=width):
            mass = Q(1, count)
            output = []
            for i, accepted in zip(row, mask, strict=True):
                mass *= rates[i] if accepted else 1 - rates[i]
                output.append(i if accepted else None)
            if mass:
                result[tuple(output)] += mass
    return result


def following(rounds):
    return rounds - 1 if rounds else rounds


@cache
def law(rates, width, rounds):
    """Eliminate the self-loop with no acceptances, leaving a finite recursion."""
    if not width:
        return {(): Q(1)}, Q(0), Q(0)
    after = following(rounds)
    calls, steps, stay = Q(width), Q(1), Q(0)
    mass = defaultdict(int)
    for row, chance in transitions(rates, width, rounds != 0).items():
        left = row.count(None)
        if left == width and after == rounds:
            stay += chance
            continue
        suffix, extra, wait = law(rates, left, after)
        calls += chance * extra
        steps += chance * wait
        for labels, p in suffix.items():
            it = iter(labels)
            outcome = tuple(next(it) if x is None else x for x in row)
            mass[outcome] += chance * p
    return (
        {x: p / (1 - stay) for x, p in mass.items()},
        calls / (1 - stay),
        steps / (1 - stay),
    )


@cache
def complete(rates, width, rounds, deadline):
    if not width or not deadline:
        return Q(width == 0)
    return sum(
        p * complete(rates, row.count(None), following(rounds), deadline - 1)
        for row, p in transitions(rates, width, rounds != 0).items()
    )


def miss(mass, mark):
    return sum(p * prod(1 - mark[i] for i in row) for row, p in mass.items())


def tape(*values):
    sequence = iter(values)
    return lambda _: next(sequence)


def two_estimates(x, y):
    bits = iter((x, y))
    return lambda i: int(i == 0) + next(bits)


class Resampling(unittest.TestCase):
    def test_uniform_partial_shuffle(self):
        for m in range(1, 6):
            for k in range(1, m + 1):
                choices = product(*(range(m - i) for i in range(k)))
                rows = [proposals(m, k, True, tape(*c)) for c in choices]
                self.assertEqual(Counter(rows), Counter(permutations(range(m), k)))

    def test_random_estimates_and_retries(self):
        # A fair bit plus one on parent 0, just the bit on parent 1. Bound two.
        for distinct in (False, True):
            seen = Counter()
            for a, b in product(range(2), range(1 if distinct else 2)):
                for x, y, u, v in product(range(2), repeat=4):
                    row = attempt(
                        2, 2, 2, two_estimates(x, y), tape(a, b, u, v), distinct
                    )
                    seen[row] += 1
            self.assertEqual(
                {x: Q(n, seen.total()) for x, n in seen.items()},
                transitions(PANEL, 2, distinct),
            )
        self.assertEqual(
            select(
                2, 2, 2, tape(2, 0, 1), tape(0, 0, 1, 1, 1, 0), distinct_rounds=None
            ),
            Batch((0, 1), 3, 2, 3),
        )

    def test_switch_between_rounds(self):
        # Both first attempts fail. A second shuffle would forbid equal labels.
        for h, expected in (
            (0, (0, 0, 0, 0)),
            (1, (0, 2, 0, 0)),
            (2, (0, 2, 0, 2)),
            (None, (0, 2, 0, 2)),
        ):
            seen = []

            def probe(i, labels=seen):
                labels.append(i)
                return int(len(labels) > 2)

            batch = select(
                3, 2, 1, probe, tape(*([0] * 8)), distinct_rounds=h, max_rounds=2
            )
            self.assertEqual(tuple(seen), expected)
            self.assertEqual(
                batch, Batch(expected[2:], 4, 2, 4 if h is None else 2 * h)
            )
            self.assertEqual(batch.draws, 8)

    def test_round_limit(self):
        for cap in (0, 2):
            with self.assertRaises(Incomplete) as caught:
                select(
                    3, 2, 1, lambda _: 0, lambda _: 0, distinct_rounds=1, max_rounds=cap
                )
            stop = caught.exception
            self.assertEqual(
                (stop.rounds, stop.attempts, stop.pending), (cap, 2 * cap, 2)
            )
            self.assertEqual((stop.shuffled, stop.draws), (min(cap, 1) * 2, cap * 4))
        with self.assertRaises(Incomplete) as caught:
            select(3, 2, 1, tape(0, 1, 0), lambda _: 0, distinct_rounds=1, max_rounds=2)
        stop = caught.exception
        self.assertEqual((stop.pending, stop.attempts, stop.shuffled), (1, 3, 2))

    def test_envelope(self):
        for value in (-1, 3, 1.5):
            with self.assertRaises(ValueError):
                select(2, 1, 2, tape(value), lambda _: 0)
        for rounds in (None, 1, -1):
            with self.assertRaises(ValueError):
                select(1, 2, 2, lambda _: 2, lambda _: 0, distinct_rounds=rounds)
        with self.assertRaises(ValueError):
            select(1, 2, 2, lambda _: 2, lambda _: 0, max_rounds=-1)
        self.assertEqual(
            select(1, 2, 2, lambda _: 2, lambda _: 0), Batch((0, 0), 2, 1, 0)
        )

    def test_different_events_can_correlate_positively(self):
        rates = (Q(1, 10), Q(1), Q(1, 10))
        joint = []
        for h in (0, 1):
            mass, _, _ = law(rates, 2, h)
            first = sum(p for (i, _), p in mass.items() if i >= 1)
            second = sum(p for (_, j), p in mass.items() if j == 2)
            self.assertEqual((first, second), (Q(11, 12), Q(1, 12)))
            joint.append(sum(p for (i, j), p in mass.items() if i >= 1 and j == 2))
        self.assertEqual(joint, [Q(11, 144), Q(371, 4800)])
        self.assertEqual(joint[1] - joint[0], Q(13, 14400))

    def test_two_confirmations_can_improve_with_three_slots(self):
        for h, expected in ((0, Q(20, 27)), (1, Q(1))):
            mass, _, _ = law((Q(1),) * 3, 3, h)
            self.assertEqual(
                sum(p for row, p in mass.items() if row.count(0) <= 1), expected
            )

    def test_survival_and_latency(self):
        for rounds, both, steps in (
            (0, Q(1, 16), Q(8, 3)),
            (1, Q(7, 256), Q(11, 4)),
            (None, Q(1, 52), Q(36, 13)),
        ):
            mass, calls, wait = law(PANEL, 2, rounds)
            self.assertEqual((calls, wait), (4, steps))
            self.assertEqual(mass[1, 1], both)
            self.assertEqual(mass[0, 0], Q(1, 2) + both)
            self.assertEqual(miss(mass, (0, Q(1, 8))), Q(15, 16) + both / 64)
        self.assertEqual(complete(PANEL, 2, None, 1), Q(3, 16))
        self.assertEqual(complete(PANEL, 2, 0, 1), Q(1, 4))

    def test_mark_sets_marginals_and_pair_covariance(self):
        panels = (
            PANEL,
            (*PANEL, Q(0)),
            (*PANEL, Q(1, 2)),
            (Q(1),) * 3,
            (Q(1, 10), Q(1), Q(1, 10)),
        )
        for rates, width in ((s, n) for s in panels for n in range(2, len(s) + 1)):
            m = len(rates)
            target = tuple(s / sum(rates) for s in rates)
            previous, previous_wait, earlier = None, 0, 0
            for rounds in (0, 1, 2, None):
                mass, calls, wait = law(rates, width, rounds)
                self.assertEqual(sum(mass.values()), 1)
                self.assertEqual(calls, width / mean(rates))
                self.assertGreaterEqual(wait, previous_wait)
                for pos, i in product(range(width), range(m)):
                    self.assertEqual(
                        sum(p for x, p in mass.items() if x[pos] == i), target[i]
                    )
                if previous:
                    for mark in product((0, Q(1, 8), 1), repeat=m):
                        self.assertLessEqual(miss(mass, mark), miss(previous, mark))
                    for t in range(1, 6):
                        self.assertLessEqual(
                            complete(rates, width, rounds, t),
                            complete(rates, width, earlier, t),
                        )
                previous, previous_wait, earlier = mass, wait, rounds
                both = transitions(rates, 2, True).get((None, None), Q(0))
                factor = (
                    1 / (1 - both)
                    if rounds is None
                    else sum(both**j for j in range(rounds))
                )
                for f in product((-2, 0, 1), repeat=m):
                    mu = sum(p * x for p, x in zip(target, f, strict=True))
                    covariance = sum(
                        p * (f[i] - mu) * (f[j] - mu) for (i, j, *_), p in mass.items()
                    )
                    spread = mean(
                        (s * (x - mu)) ** 2 for s, x in zip(rates, f, strict=True)
                    )
                    self.assertEqual(covariance, -spread * factor / (m - 1))

    def test_scale_and_cached_weights(self):
        hit = both = joint = Q(0)
        for row, p in transitions(PANEL, 2, True).items():
            count = 2 - row.count(None)
            if count:
                chance = Q(row.count(1), count)
                hit += p * chance
                both += p * chance**2
            future = (row.count(1) + row.count(None) * PANEL[1]) / 2
            joint += p * count * future / 2
        positive = 1 - transitions(PANEL, 2, True)[None, None]
        self.assertEqual((hit / positive, both / positive), (Q(5, 26), Q(7, 52)))
        self.assertEqual(joint, Q(19, 128))
        self.assertNotEqual(joint, mean(PANEL) * Q(1, 4))

    def test_strata_have_interior_zeros(self):
        for p, expected in ((Q(1, 4), 0), (Q(1, 2), 0), (Q(3, 4), Q(1, 5))):
            q = p / (p + Q(1, 2))
            # B occupies [0, q). These exact bins include the split in each stratum.
            offsets = [Q(2 * i + 1, 2 * q.denominator) for i in range(q.denominator)]
            for pairs in (
                zip(offsets, offsets, strict=True),
                product(offsets, repeat=2),
            ):
                counts = [int(u < 2 * q) + int(v + 1 < 2 * q) for u, v in pairs]
                self.assertEqual(mean(map(Q, counts)), 2 * q)
                self.assertEqual(Q(counts.count(2), len(counts)), expected)

    def test_heterogeneous_bounds(self):
        rates = (Q(1, 2), Q(1, 128))
        equal, calls, _ = law(rates, 2, None)
        self.assertEqual(calls, Q(512, 65))
        self.assertEqual(sum(p for (i, _), p in equal.items() if i == 1), Q(1, 65))
        # Known individual bounds 1 and 1/64 make both conditional coins fair.
        self.assertEqual(2 * (1 + Q(1, 64)) / sum(rates), 4)

    def test_neutral_ancestry(self):
        for rounds, final, repeated in (
            (0, Q(1, 2), Q(1, 16)),
            (None, Q(16, 31), Q(16, 81)),
        ):
            for depth, s, expected in ((1, Q(1, 16), final), (4, Q(1, 2), repeated)):
                mass, calls, _ = law((s, s), 2, rounds)
                distinct = sum(p for (i, j), p in mass.items() if i != j)
                self.assertEqual(distinct**depth, expected)
                factors = sum(Q(1, 2) ** j for j in range(4 // depth))
                self.assertEqual(calls * factors * depth / 2, 30 if depth == 1 else 8)


if __name__ == "__main__":
    unittest.main()
