"""Exact comparison of raw tickets and a shared discovery record on tiny menus."""

import unittest
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from math import prod


def terminals(prior, k):
    support = [i for i, w in enumerate(prior) if w]
    for tail in product(support, repeat=k):
        yield tail, prod(F(prior[i], sum(prior)) for i in tail)


def plans(prior, low, high, k):
    """Enumerate terminal vectors and visible events. None closes a list."""
    total = sum(prior)
    stop = low * total

    def visit(seen, left, events, mass):
        limit = stop + (total - sum(prior[i] for i in seen)) * (high - low)
        closed = mass * F(stop, limit)
        if left == 1:
            yield (*events, None), closed
        else:
            yield from visit(seen, left - 1, (*events, None), closed)
        for i, count in enumerate(prior):
            if count and i not in seen and high > low:
                new = mass * F(count * (high - low), limit)
                yield from visit(seen | {i}, left, (*events, i), new)

    for tail, chance in terminals(prior, k):
        for events, mass in visit(set(tail), k, (), chance):
            yield tail, events, mass


def replay(prior, low, high, tail, events, paid, *, gaps=True):
    """Enumerate the product law of winners conditional on a fixed record."""
    total = sum(prior)
    seen = set(tail)
    rows = []
    wins = defaultdict(F)
    live = F(1)
    for label in events:
        if gaps:
            g = low * total + (total - sum(prior[i] for i in seen)) * (high - low)
            hit = {i: prior[i] * (paid[i] - low) for i in seen}
            scale = live / (g + sum(hit.values()))
            for i, weight in hit.items():
                wins[i] += scale * weight
            live = scale * g
        if label is None:
            wins[tail[len(rows)]] += live
            rows.append({i: w for i, w in wins.items() if w})
            wins = defaultdict(F)
            live = F(1)
        else:
            take = live * F(paid[label] - low, high - low)
            wins[label] += take
            live -= take
            seen.add(label)
    return {
        winners: prod(row[i] for row, i in zip(rows, winners, strict=True))
        for winners in product(*rows)
    }


def raw(prior, low, high, tail, m):
    """Condition only on terminals. Remove self loops from the raw ticket chain."""
    total = sum(prior)

    @cache
    def visit(index, seen, winner):
        if index == len(tail):
            return {((), ()): F(1)}
        mass = defaultdict(F)
        loops = 0
        chosen = tail[index] if winner is None else winner
        for (events, wins), w in visit(index + 1, seen, None).items():
            mass[(None, *events), (chosen, *wins)] += low * total * w
        for i, count in enumerate(prior):
            if not count or low == high:
                continue
            token = () if i in seen else (i,)
            first = i if winner is None else winner
            for width, result in ((m[i] - low, first), (high - m[i], winner)):
                if not width:
                    continue
                if not token and result == winner:
                    loops += count * width
                    continue
                for (events, wins), w in visit(index, seen | {i}, result).items():
                    mass[token + events, wins] += count * width * w
        return {key: w / (total * high - loops) for key, w in mass.items()}

    return visit(0, frozenset(tail), None)


def subsets(labels):
    for size in range(1, len(labels) + 1):
        for subset in combinations(labels, size):
            yield frozenset(subset)


def batches(prior, low, high, k):
    out = defaultdict(F)
    for tail, events, chance in plans(prior, low, high, k):
        out[frozenset(tail + events) - {None}] += chance
    return out


def product_law(prior, m, k):
    weights = {i: p * m[i] for i, p in enumerate(prior) if p}
    total = sum(weights.values())
    return {
        winners: prod(F(weights[i], total) for i in winners)
        for winners in product(weights, repeat=k)
    }


class DiscoveryTests(unittest.TestCase):
    def check_menu(self, prior, low, high, k, m):
        law = defaultdict(F)
        records = defaultdict(dict)
        for tail, events, chance in plans(prior, low, high, k):
            paid = {i: m[i] for i in tail + events if i is not None}
            self.assertEqual(len(events), k + len(paid) - len(set(tail)))
            self.assertTrue(all(prior[i] > 0 for i in paid))
            result = replay(prior, low, high, tail, events, paid)
            self.assertEqual(sum(result.values()), 1)
            for wins, weight in result.items():
                records[tail][events, wins] = chance * weight
                law[wins] += chance * weight
        self.assertEqual(law, product_law(prior, m, k))
        for tail, chance in terminals(prior, k):
            direct = raw(prior, low, high, tail, m)
            self.assertEqual(
                records[tail], {key: chance * w for key, w in direct.items()}
            )

    def test_joint_records(self):
        for m in product((1, 3), repeat=3):
            self.check_menu((1, 2, 1), 1, 3, 2, m)
        self.check_menu((2, 0, 1, 3), 1, 3, 3, (3, 1, 1, 2))
        self.check_menu((2, 0, 1), 3, 3, 4, (3, 3, 3))
        self.check_menu((0, 3), 1, 3, 2, (1, 2))
        top = 2**64 - 1
        self.check_menu((top - 2, 0, 2), 1, top, 3, (top, 1, 2))

    def test_subset_costs(self):
        prior = (1, 0, 2, 3)
        for low, high, k in ((1, 3, 1), (2, 3, 3), (2, 2, 2)):
            law = batches(prior, low, high, k)
            self.assertEqual(sum(law.values()), 1)
            for subset in subsets(range(len(prior))):
                weight = sum(prior[i] for i in subset)
                miss = (sum(prior) - weight) * low
                expected = 1 - F(miss, miss + weight * high) ** k
                self.assertEqual(sum(w for q, w in law.items() if q & subset), expected)
                alternate = sum(
                    (-1) ** (len(a) + 1) * sum(w for q, w in law.items() if q & a)
                    for a in subsets(subset)
                )
                self.assertEqual(
                    alternate, sum(w for q, w in law.items() if subset <= q)
                )

    def test_missing_gaps(self):
        low, high = 1, 2
        prior, m = (1, 1), (1, 2)
        wrong = defaultdict(F)
        for tail, events, chance in plans(prior, low, high, 2):
            for wins, w in replay(
                prior, low, high, tail, events, m, gaps=False
            ).items():
                wrong[wins] += chance * w
        self.assertEqual(wrong[1, 1], F(1, 4))
        self.assertEqual(product_law(prior, m, 2)[1, 1], F(4, 9))

    def test_full_cost(self):
        p = (1, 3, 2, 4)
        support = frozenset(range(len(p)))
        law = batches(p, 1, 3, 2)
        differences = [F(0)] * len(p)
        for high in subsets(support):
            m = [3 if i in high else 1 for i in range(len(p))]
            winners = product_law(p, m, 2)
            value = sum(w for pair, w in winners.items() if set(pair) & high)
            self.assertEqual(value, sum(w for q, w in law.items() if q & high))
            for i in high:
                first = sum(w for pair, w in winners.items() if pair[0] == i)
                differences[i] += (-1) ** (len(high) + 1) * first
        self.assertTrue(all(0 < value <= 4 * law[support] for value in differences))

    def test_same_marginals(self):
        # A different one-batch design for all endpoint worlds on three labels.
        support = frozenset(range(3))
        alternative = {a: F((7, 6, 1)[len(a) - 1], 40) for a in subsets(support)}
        self.assertEqual(sum(alternative.values()), 1)
        for m in product((1, 2), repeat=3):
            out = defaultdict(F)
            for batch, chance in alternative.items():
                high = {i for i in batch if m[i] == 2}
                choices = (
                    batch - high
                    if len(high) == 2 and len(batch) == 3
                    else high or batch
                )
                for i in choices:
                    out[i,] += chance / len(choices)
            self.assertEqual(out, product_law((1, 1, 1), m, 1))
        for k in (1, 2, 3):
            original = batches((1, 1, 1), 1, 2, k)
            other = defaultdict(F)
            for draws in product(alternative, repeat=k):
                other[frozenset.union(*draws)] += prod(alternative[q] for q in draws)
            for i in support:
                self.assertEqual(
                    sum(w for q, w in original.items() if i in q),
                    sum(w for q, w in other.items() if i in q),
                )
            self.assertLess(other[support], original[support])
            self.assertGreaterEqual(4 * other[support], original[support])
            if k == 1:
                self.assertEqual(4 * other[support], original[support])


if __name__ == "__main__":
    unittest.main()
