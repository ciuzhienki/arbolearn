"""Small exhaustive checks independent of the long-horizon moment recursion."""

import unittest
from collections import defaultdict
from fractions import Fraction as Q
from itertools import permutations, product
from statistics import mean, pvariance

from relink import Path, Record, backward, forward
from screen import METHODS, Law, combined, oracle

HALF = Q(1, 2)


def coin(p):
    return ((0, 1 - p), (1, p))


def step(state, reward, action=0, discount=1):
    return Record(state, action, Q(3 if action else 1, 4), HALF, reward, discount)


def plain(batch):
    scores = defaultdict(list)
    for path in batch:
        suffix = Q(0)
        for event in reversed(path.rows):
            suffix = (
                event.target / event.proposal * (event.reward + event.discount * suffix)
            )
        scores[path.root].append(path.reward + path.discount * suffix)
    return {a: mean(x) for a, x in scores.items()}


def permutations_at(batch, time=0):
    if time == len(batch[0].rows):
        yield batch
        return
    slots = defaultdict(list)
    for i, path in enumerate(batch):
        slots[path.rows[time].state].append(i)
    for mapping in product(*(permutations(ids) for ids in slots.values())):
        new = list(batch)
        for indices, permutation in zip(slots.values(), mapping, strict=True):
            for i, j in zip(indices, permutation, strict=True):
                rows = batch[i].rows[:time] + batch[j].rows[time:]
                new[i] = batch[i]._replace(rows=rows)
        yield from permutations_at(new, time + 1)


def exhaustive_paths(root, theta, accuracy, odds, q, depth):
    def add(z, y, mode, rows, mass):
        for action in (0, 1):
            behavior = q if action == y else 1 - q
            policy = Q(3 if action == y else 1, 4)
            one = Q(odds[action], 64) * (action - mode) + mode
            for child, chance in coin(one):
                if not chance:
                    continue
                terminal = len(rows) + 1 == depth
                reward = int(terminal and child == z)
                event = Record((y, mode), action, policy, behavior, reward)
                history = (*rows, event)
                probability = mass * behavior * chance
                if terminal:
                    yield Path(root, history), probability
                else:
                    yield from add(z, y, child, history, probability)

    for z, mass in coin(theta):
        for y, chance in coin(accuracy if z else 1 - accuracy):
            if mass and chance:
                yield from add(z, y, root, (), mass * chance)


def brute(theta, accuracy, odds, q, depth):
    totals = {m: [Q(0)] * 4 for m in METHODS}
    paths = [
        tuple(exhaustive_paths(i, Q(theta, 8), Q(accuracy, 4), odds, Q(q, 8), depth))
        for i in (0, 1)
    ]
    weight = Q(0)
    targets = [Q(0), Q(0)]
    for (left, u), (right, v) in product(*paths):
        batch = left, right
        mass = u * v
        weight += mass
        readings = {
            "Path": plain(batch),
            "Pool": backward(batch, "Pool"),
            "Table": backward(batch, "Table"),
            "Single": forward(batch, False, normalize=True),
            "Present": backward(batch, "Present"),
        }
        normalized = forward(batch, True, normalize=True)
        if (
            normalized[1] - normalized[0]
            != readings["Present"][1] - readings["Present"][0]
        ):
            raise ArithmeticError("difference after normalization")
        for i in (0, 1):
            targets[i] += mass * readings["Path"][i]
        for method, values in readings.items():
            gap = values[1] - values[0]
            wins = int(gap > 0) + HALF * (gap == 0)
            for i, number in enumerate((gap, gap**2, wins, int(gap == 0))):
                totals[method][i] += mass * number
    if weight != 1:
        raise ArithmeticError("trajectory mass")
    return targets, {m: Law(*row) for m, row in totals.items()}


def binary_gap(left, right, *, keys=(0, 0), fee=0, discount=1):
    paths = (
        Path(0, (Record(keys[0], 0, 1, 1, left),), fee, discount),
        Path(1, (Record(keys[1], 0, 1, 1, right),)),
    )
    pooled = forward(paths, True)
    ordinary = plain(paths)
    return ordinary[1] - ordinary[0], pooled[1] - pooled[0]


class Relink(unittest.TestCase):
    def test_all_pairings_with_discounts_and_unequal_root_counts(self):
        batch = (
            Path(0, (step("a", -1), step("b", 3, 1), step("x", 4)), HALF),
            Path(1, (step("a", 2, 1), step("b", 0, 0, HALF), step("y", -1))),
            Path(1, (step("a", 1), step("c", 2), step("x", 3, 1)), 1, HALF),
        )
        values = [plain(paths) for paths in permutations_at(batch)]
        self.assertEqual(len(values), 24)
        expected = {i: mean(row[i] for row in values) for i in (0, 1)}
        self.assertEqual(forward(batch, True), expected)
        self.assertEqual(backward(batch, "Pool"), expected)
        self.assertEqual(forward(batch, False), plain(batch))
        self.assertNotEqual(expected, plain(batch))
        with self.assertRaises(ValueError):
            forward(batch, True, normalize=True)

    def test_table_and_prefix_weights(self):
        common = (Record("same", 0, 1, 1, 1),)
        batch = (
            Path(0, (step("left", 0, 0), *common)),
            Path(1, (step("right", 0, 1), *common)),
        )
        self.assertEqual(forward(batch, True), {0: HALF, 1: 3 * HALF})
        self.assertEqual(backward(batch, "Table"), {0: Q(1, 4), 1: Q(3, 4)})
        self.assertEqual(backward(batch, "Present"), {0: 1, 1: 1})
        balanced = tuple(Path(i, (step(0, 1, i),)) for i in (0, 1))
        self.assertEqual(backward(balanced, "Table"), backward(balanced, "Pool"))
        with self.assertRaises(ValueError):
            forward((Path(0, (step(0, 0),)), Path(1, common + common)), True)

    def test_smaller_variance_worse_decisions(self):
        raw, pooled = [], []
        for a, b in product(range(4), repeat=2):
            x, y = binary_gap(int(a > 0), int(b > 0), fee=Q(5, 16), discount=HALF)
            raw.append(x)
            pooled.append(y)
        self.assertEqual((mean(raw), mean(pooled)), (Q(1, 16), Q(1, 16)))
        self.assertEqual((pvariance(raw), pvariance(pooled)), (Q(15, 64), Q(3, 128)))
        self.assertEqual(sum(x < 0 for x in raw), 4)
        self.assertEqual(sum(x < 0 for x in pooled), 7)

    def test_bad_key_and_crossed_streams(self):
        bad = [
            binary_gap(int(a == 0), int(b != 0)) for a, b in product(range(4), repeat=2)
        ]
        self.assertEqual([mean(col) for col in zip(*bad, strict=True)], [HALF, 0])
        crossed = [
            binary_gap(int(a == b), int(a != b), keys=(a, b))
            for a, b in product(range(2), repeat=2)
        ]
        self.assertEqual([mean(col) for col in zip(*crossed, strict=True)], [0, HALF])

    def test_proposal_depends_on_omitted_history(self):
        original = [(HALF * x + 3 * HALF) / 2 for x in (0, 2)]
        mixed = [(Q(x) + 1) / 2 for x in (0, 2)]
        self.assertEqual(mean(original), mean(mixed))
        self.assertEqual((pvariance(original), pvariance(mixed)), (Q(1, 16), Q(1, 4)))

    def test_chain(self):
        for n in (2, 4):
            raw, pooled = [], []
            for tickets in product((0, 1), repeat=2 * n):
                batch = tuple(
                    Path(
                        int(i < n // 2),
                        (step(0, 0, tickets[i]), step(0, 1, tickets[i + n])),
                        0,
                        1 if i < n // 2 else HALF,
                    )
                    for i in range(n)
                )
                for shared, records in ((False, raw), (True, pooled)):
                    values = forward(batch, shared)
                    records.append(values[1] - values[0])
            self.assertEqual(mean(raw), mean(pooled))
            self.assertEqual(pvariance(raw), Q(5, 2 * n) * (Q(5, 4) ** 2 - 1))
            self.assertEqual(pvariance(pooled), ((1 + Q(1, 4 * n)) ** 2 - 1) / 4)

    def test_label_and_decision_recursions(self):
        for q in (4, 5, 6):
            identity = (3, 3, (1, 8))
            truth, enumerated = brute(*identity, q, 2)
            self.assertEqual(truth, oracle(*identity, 2)[0])
            self.assertEqual(enumerated, combined(*identity, q, 2))
        identity = (8, 4, (24, 48))
        truth, enumerated = brute(*identity, 4, 3)
        self.assertEqual(truth, oracle(*identity, 3)[0])
        self.assertEqual(enumerated, combined(*identity, 4, 3))


if __name__ == "__main__":
    unittest.main()
