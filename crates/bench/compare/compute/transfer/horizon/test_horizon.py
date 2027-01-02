# usage: python3 -BS test_horizon.py
"""Solve finite probe choices twice, using pair maxima and exhaustive rankings."""

import unittest
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import lcm

ROUTES = tuple(range(8))
MENUS = tuple(combinations(ROUTES, 2))
END = "ACCDBCDE"


def assignments(sensor, active, spare, *, single_group=True):
    """Enumerate compatible maps, by default with just one merged group."""
    results = []
    for flip in product((0, 1), repeat=7):
        routes = tuple(
            j ^ (4 * flip[0] + 2 * flip[1 + j // 4] + flip[3 + j // 2]) for j in ROUTES
        )
        word = "".join(END[routes.index(j)] for j in ROUTES)
        # A permutation fixes each endpoint's sensor label if it is consistent.
        label = dict(zip(word, sensor, strict=True))
        if "".join(label[t] for t in word) != sensor:
            continue
        if single_group and sum(n > 1 for n in Counter(label.values()).values()) != 1:
            continue
        results.append((tuple(sorted(routes[j] for j in active)), routes[spare]))
    return sorted(results)


def weights(maps, q):
    for (a, b), other in maps:
        yield (a, b), (1 - q) / len(maps)
        yield (a, other), q / (2 * len(maps))
        yield (b, other), q / (2 * len(maps))


def solve(maps, q):
    """Return the unprobed score and eight pairs of immediate and later values."""
    worlds = tuple(weights(maps, q))

    def reward(records):
        paid = [sum((w for pair, w in records if j in pair), F(0)) for j in ROUTES]
        return sum(max(paid[a], paid[b]) for a, b in MENUS) / len(MENUS)

    choices = []
    for j in ROUTES:
        yes = [(s, w) for s, w in worlds if j in s]
        no = [(s, w) for s, w in worlds if j not in s]
        choices.append((sum((w for _, w in yes), F(0)), reward(yes) + reward(no)))
    return reward(worlds), choices


def exhaustive(maps, q):
    """Try every fixed ordering of possible winners after each observed answer."""
    outcomes = []
    for (a, b), z in maps:
        for removed in (a, b, z):
            score = (q / 2 if removed != z else 1 - q) / len(maps)
            outcomes.append(({a, b, z} - {removed}, score))
    live = sorted(set().union(*(s for s, _ in outcomes)))
    scale = lcm(*(weight.denominator for _, weight in outcomes))
    units = [(s, int(weight * scale)) for s, weight in outcomes]
    # Moving never-paying routes below the possible winners cannot reduce return.
    rankings = []
    for order in permutations(live):
        sequence = order + tuple(j for j in ROUTES if j not in live)
        points = [0] * 8
        for k, j in enumerate(sequence):
            points[j] = 7 - k
        rankings.append([n * sum(points[j] for j in s) for s, n in units])

    def best(indices):
        return F(max(sum(row[k] for k in indices) for row in rankings), 28 * scale)

    all_worlds = set(range(len(outcomes)))
    values = []
    for j in ROUTES:
        hits = {k for k, (s, _) in enumerate(outcomes) if j in s}
        values.append(
            (
                sum((outcomes[k][1] for k in hits), F(0)),
                best(hits) + best(all_worlds - hits),
            )
        )
    return best(all_worlds), values


def optimal(profile, remaining, pay):
    no_probe, probes = profile
    returns = [(remaining + 1) * no_probe]
    returns.extend(pay * now + remaining * later for now, later in probes)
    return {k - 1 for k, v in enumerate(returns) if v == max(returns)}


class Horizon(unittest.TestCase):
    def test_known_correspondence(self):
        known = [((0, 4), 7)]
        for q in (F(0), F(1, 4), F(1, 2), F(2, 3), F(3, 4), F(1)):
            profile = solve(known, q)
            self.assertEqual(profile, exhaustive(known, q))
            _, scores = profile
            self.assertEqual(scores[7], (q, (13 - q / 2) / 28))
            self.assertEqual(scores[0], (1 - q / 2, (13 - min(1 - q, q / 2)) / 28))
            self.assertEqual(scores[0], scores[4])

    def test_unknown_replacement(self):
        old = {0, 4}
        possible = [{x, y} for x in old for y in (6, 7)]
        # For each possible probe, some move gives the same answer as no move.
        for j in ROUTES:
            self.assertTrue(any((j in s) == (j in old) for s in possible))

    def test_known_source_winners_do_not_identify_a_move(self):
        # Two groups of orderings swap which old reward set the sensor predicts.
        maps = assignments("01112113", (0, 4), 7)
        self.assertEqual(Counter(maps), {((0, 4), 7): 2, ((0, 7), 4): 2})
        moved = (0, 7)
        self.assertIn(moved, {old for old, _ in maps})

    def test_probe_tie_can_hide_a_move(self):
        maps = assignments("01202031", (0, 4), 7)
        self.assertEqual(maps, [((2, 4), 6)])
        old, spare = maps[0]
        scores = [int(i in old) for i in ROUTES]
        probe = min(ROUTES, key=lambda i: abs(2 * scores[i] - 1))
        self.assertEqual(probe, 0)
        for kept in old:
            moved = (kept, spare)
            self.assertEqual(probe in old, probe in moved)
            self.assertNotEqual(spare in old, spare in moved)

    def test_pair(self):
        maps = assignments("01123120", (0, 7), 4)
        self.assertEqual(maps, [((0, 7), 4), ((3, 6), 4)])
        self.assertEqual(maps, assignments("01123120", (0, 7), 4, single_group=False))
        profile = solve(maps, F(1, 2))
        self.assertEqual(profile, exhaustive(maps, F(1, 2)))
        start, scores = profile
        self.assertEqual(start, F(41, 112))
        self.assertEqual(scores[4], (F(1, 2), F(45, 112)))
        for i in (0, 3, 6, 7):
            self.assertEqual(scores[i], (F(3, 8), F(48, 112)))
        for i in (1, 2, 5):
            self.assertEqual(scores[i], (0, start))
        # One purchase at the start of ten slots leaves eight ordinary offers.
        old = scores[0][0] + 8 * scores[0][1]
        replacement = scores[4][0] + 8 * scores[4][1]
        self.assertEqual((old, replacement), (F(426, 112), F(416, 112)))
        self.assertEqual(F(4, 28) * (old - replacement), F(5, 392))
        for pay, threshold in ((1, 5), (0, 6)):
            for n in (0, threshold - 1, threshold, 50):
                expected = {0, 3, 6, 7} if n >= threshold else ({4} if pay else {-1})
                self.assertEqual(optimal(profile, n, pay), expected)

    def test_triple(self):
        maps = assignments("01120120", (0, 4), 7)
        self.assertEqual(maps, [((0, 4), 7), ((1, 5), 2)])
        profile = solve(maps, F(3, 4))
        self.assertEqual(profile, exhaustive(maps, F(3, 4)))
        self.assertEqual(profile[0], F(148, 448))
        self.assertEqual(optimal(profile, 0, 1), {2, 7})
        self.assertEqual(optimal(profile, 3, 0), {-1})
        self.assertEqual(optimal(profile, 4, 0), {2, 7})
        for i in (2, 7):
            self.assertEqual(profile[1][i], (F(3, 8), F(186, 448)))
        for i in (0, 1, 4, 5):
            self.assertEqual(profile[1][i], (F(5, 16), F(181, 448)))
        # For a required probe, the best remaining route dominates on both scores.
        for reward, later in profile[1]:
            self.assertLessEqual(reward, F(3, 8))
            self.assertLessEqual(later, F(186, 448))

    def test_three_labels_can_hide_two_separate_mergers(self):
        maps = assignments("01120120", (0, 4), 7, single_group=False)
        self.assertEqual(maps, [((0, 4), 7), ((1, 5), 2), ((1, 6), 3), ((3, 4), 6)])
        profile = solve(maps, F(3, 4))
        self.assertEqual(profile, exhaustive(maps, F(3, 4)))
        self.assertEqual(profile[0], F(268, 896))
        for i in (3, 6):
            self.assertEqual(profile[1][i], (F(11, 32), F(318, 896)))
        for i in (1, 4):
            self.assertEqual(profile[1][i], (F(5, 16), F(329, 896)))
            for j in (0, 2, 5, 7):
                self.assertGreater(profile[1][i][0], profile[1][j][0])
                self.assertGreater(profile[1][i][1], profile[1][j][1])
        self.assertEqual(optimal(profile, 2, 1), {3, 6})
        self.assertEqual(optimal(profile, 3, 1), {1, 4})
        self.assertEqual(optimal(profile, 4, 0), {-1})
        self.assertEqual(optimal(profile, 5, 0), {1, 4})


if __name__ == "__main__":
    unittest.main()
