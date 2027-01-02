# usage: python3 -BS test_minimax.py
"""Certify guarantees over all probabilities of a reward moving."""

import unittest
from fractions import Fraction as F
from functools import cache
from itertools import combinations

from test_feedback import ALL, MASKS, MENUS, best_count, direct, value


def rank(pair, weight, side):
    """Maximize the weighted sum, then the selected endpoint."""
    x, y = pair
    total = (weight.denominator - weight.numerator) * x + weight.numerator * y
    return total, pair[side]


@cache
def pair_scores(b, k, state, fixed, weight, side, opening=False):
    """Propagate both endpoint returns in units of 1 / (4 * 28**b)."""
    if not b or not state:
        return 0, 0
    if not k and b > 1:
        # Without more observations the same menu decision remains optimal.
        scores = pair_scores(1, 0, state, fixed, weight, side)
        return tuple(b * 28 ** (b - 1) * x for x in scores)

    def key(pair):
        return rank(pair, weight, side)

    must = fixed and k
    if not must:
        wait = pair_scores(b - 1, k, state, fixed, weight, side)
    options = []
    for mask in MASKS:
        hit = state & mask
        # Each of the first two worlds weighs 1/2 under persistence.
        # Each remaining world weighs 1/4 conditional on a move.
        x = 2 * (hit & 3).bit_count() * 28 ** (b - 1)
        y = (hit >> 2).bit_count() * 28 ** (b - 1)
        choices = [] if must else [(x + wait[0], y + wait[1])]
        if k and b >= 2:
            yes = pair_scores(b - 2, k - 1, hit, fixed, weight, side)
            no = pair_scores(b - 2, k - 1, state ^ hit, fixed, weight, side)
            choices.append((x + 28 * (yes[0] + no[0]), y + 28 * (yes[1] + no[1])))
        options.append(max(choices, key=key))
    if opening:
        return tuple(max(options[i], options[j], key=key) for i, j in MENUS)
    ordered = sorted(options, key=key)
    return tuple(sum(i * p[t] for i, p in enumerate(ordered)) for t in (0, 1))


def support(b, fixed, weight, side):
    """Return the endpoint scores of one deterministic optimal plan."""
    counts = range(min(b // 2, 2) + 1) if fixed else (2,)
    raw = max(
        (pair_scores(b, k, ALL, fixed, weight, side) for k in counts),
        key=lambda row: rank(row, weight, side),
    )
    return tuple(F(p, 4 * 28**b) for p in raw)


def oracle(b, fixed):
    return tuple(support(b, fixed, F(t), t)[t] for t in (0, 1))


def guarantee(b, fixed, benchmark=(0, 0)):
    """Expose two plans whose mixture meets the supporting upper bound."""

    def point(weight, side):
        x, y = support(b, fixed, weight, side)
        return x - benchmark[0], y - benchmark[1]

    left, right = point(F(0), 1), point(F(1), 0)
    if left[0] <= left[1]:
        return F(0), left, left
    if right[1] <= right[0]:
        return F(1), right, right
    while True:
        # Intersect the two plans as affine functions of the endpoint weight.
        weight = (left[0] - right[0]) / (left[0] - left[1] + right[1] - right[0])
        x = point(weight, 0)
        if x[0] < x[1]:
            right = x
            continue
        y = point(weight, 1)
        if y[0] > y[1]:
            left = y
            continue
        return weight, x, y


def rounded(scores):
    return " ".join(f"{float(s):.6f}" for s in scores)


@cache
def replay_endpoints(budget, fixed, weight, side):
    """Rebuild a supporting plan and play it in each world, before averaging."""
    winners = ((0, 7), (3, 6), (4, 0), (4, 7), (4, 3), (4, 6))
    menus = tuple(combinations(range(8), 2))
    worlds = tuple(range(6))
    return_scale = 4 * 28**budget
    stay, move = weight.denominator - weight.numerator, weight.numerator

    def totals(row):
        return 2 * sum(row[:2]), sum(row[2:])

    def order(row):
        old, moved = totals(row)
        return old * stay + moved * move, (old, moved)[side]

    @cache
    def play(b, k, possible):
        if not b or not possible:
            return (0,) * 6
        scale = 28 ** (b - 1)
        if not k and b > 1:
            return tuple(b * scale * x for x in play(1, 0, possible))
        hold = None if fixed and k else play(b - 1, k, possible)
        options = []
        for route in range(8):
            hits = tuple(i in possible and route in winners[i] for i in worlds)
            choices = []
            if hold is not None:
                choices.append(tuple(hits[i] * scale + hold[i] for i in worlds))
            if k and b >= 2:
                # Only an observed answer can split the possible worlds.
                next_rows = [
                    play(b - 2, k - 1, tuple(i for i in possible if hits[i] == answer))
                    for answer in (False, True)
                ]
                choices.append(
                    tuple(hits[i] * scale + 28 * next_rows[hits[i]][i] for i in worlds)
                )
            # The same action must be used in every still possible world.
            options.append(max(choices, key=order))
        keys = tuple(map(order, options))
        selected = tuple(options[a if keys[a] >= keys[c] else c] for a, c in menus)
        if not fixed and b == budget:
            return selected
        return tuple(map(sum, zip(*selected, strict=True)))

    if fixed:
        plans = [play(budget, k, worlds) for k in range(min(2, budget // 2) + 1)]
        rows = [max(plans, key=order)]
    else:
        rows = play(budget, 2, worlds)
    play.cache_clear()
    return tuple(tuple(F(n, return_scale) for n in totals(row)) for row in rows)


class Minimax(unittest.TestCase):
    def check_bound(self, b, fixed, oracle_pair=(0, 0)):
        w, x, y = guarantee(b, fixed, oracle_pair)
        self.assertTrue(0 <= w <= 1)
        upper = (1 - w) * x[0] + w * x[1]
        self.assertEqual(upper, (1 - w) * y[0] + w * y[1])
        pure = max(min(x), min(y))
        if pure == upper:
            return upper, pure, w
        self.assertTrue(0 < w < 1)
        self.assertGreater(x[0], x[1])
        self.assertGreater(y[1], y[0])
        p = (y[1] - y[0]) / (x[0] - x[1] + y[1] - y[0])
        self.assertTrue(0 < p < 1)
        if b == 38 and oracle_pair == oracle(b, True):
            self.assertEqual(rounded([p]), "0.773791")
        for side in (0, 1):
            self.assertEqual(p * x[side] + (1 - p) * y[side], upper)
        return upper, pure, w

    def test_pure_optimum(self):
        self.assertEqual(self.check_bound(0, False), (0, 0, 0))
        for weight, offsets in enumerate(((2, 0), (0, 2))):
            score, pure, w = self.check_bound(1, False, offsets)
            self.assertEqual(w, weight)
            self.assertEqual(score, pure)

    def test_shared_prior(self):
        for b in (8, 16, 32, 37, 38):
            for fixed, score in ((True, best_count(b, "prefix")[0]), (False, value(b))):
                for side in (0, 1):
                    x, y = support(b, fixed, F(1, 2), side)
                    self.assertEqual((x + y) / 2, score)

    def test_first_floor_gain(self):
        for b in range(1, 7):
            for fixed in (True, False):
                floor, _, _ = self.check_bound(b, fixed)
                self.assertEqual(floor, F(5 * b, 14))
        static, _, _ = self.check_bound(7, True)
        joint, pure, _ = self.check_bound(7, False)
        self.assertEqual(static, F(5, 2))
        self.assertEqual(joint - static, F(1, 42))
        self.assertEqual(pure - static, F(1, 392))

    def test_distinct_objectives(self):
        for b, row, denominator in (
            (8, "2.884354 2.932447 0.048094 -0.279974 0.294005", 129),
            (16, "6.214286 6.333774 0.119488 -0.290978 0.388380", 81),
            (32, "13.067602 13.402935 0.335333 -0.060400 0.486451", 3),
            (37, "15.265352 15.661889 0.396537 -0.005697 0.532886", 3),
            (38, "15.704902 16.114163 0.409261 0.005754 0.541094", 3),
        ):
            static, _, _ = self.check_bound(b, True)
            joint, pure, _ = self.check_bound(b, False)
            margin, _, weight = self.check_bound(b, False, oracle(b, True))
            neg_regret, _, _ = self.check_bound(b, False, oracle(b, False))
            self.assertEqual(
                rounded((static, joint, joint - static, margin, -neg_regret)), row
            )
            self.assertGreater(pure, static)
            self.assertEqual((4 * 28**b * joint).denominator, denominator)
            if b == 38:
                self.assertEqual(weight, F(26, 47))
                self.assertEqual((4 * 28**b * margin).denominator, 47)

    def test_endpoint_replay(self):
        for b in (8, 16, 32, 37, 38):
            for fixed, reference in (
                (True, (0, 0)),
                (False, (0, 0)),
                (False, oracle(b, True)),
                (False, oracle(b, False)),
            ):
                w, x, y = guarantee(b, fixed, reference)
                for side, expected in enumerate((x, y)):
                    rows = replay_endpoints(b, fixed, w, side)
                    endpoints = tuple(map(sum, zip(*rows, strict=True)))
                    actual = tuple(
                        a - r for a, r in zip(endpoints, reference, strict=True)
                    )
                    self.assertEqual(actual, expected)

    def test_first_positive_margin(self):
        w = F(26, 47)
        # A negative upper bound suffices. The weight need not minimize it.
        for b in range(1, 38):
            x, y = support(b, False, w, 0)
            u, v = oracle(b, True)
            self.assertLess((1 - w) * (x - u) + w * (y - v), 0)
        b = 38
        opening = [pair_scores(b, 2, ALL, False, w, t, True) for t in (0, 1)]
        # An ordinary opening offer can choose which side to favor in ties.
        plan = [opening[int(0 in pair)][i] for i, pair in enumerate(MENUS)]
        baseline = oracle(b, True)
        self.assertEqual(baseline, (F(3245, 196), F(1553, 98)))
        margins = [
            F(sum(row[t] for row in plan), 4 * 28**b) - baseline[t] for t in (0, 1)
        ]
        self.assertGreater(min(margins), 0)
        self.assertEqual(rounded(margins), "0.004583 0.006699")
        split = [replay_endpoints(b, False, w, t) for t in (0, 1)]
        for i, menu in enumerate(MENUS):
            self.assertEqual(
                split[0 in menu][i], tuple(F(v, 4 * 28**b) for v in plan[i])
            )

    def test_support_with_repeated_outcomes(self):
        # The independent solver uses 4 * denominator equally likely draws.
        b = 38
        for w in (F(0), F(26, 47), F(1)):
            n, m = w.denominator - w.numerator, w.numerator
            draw = tuple(
                outcome
                for a, c in ((0, 7), (3, 6))
                for outcome in ((a, c),) * (2 * n) + ((a, 4), (4, c)) * m
            )
            for fixed in (False, True):
                options = [(), (0,), (0, 1)] if fixed else [2]
                score = max(direct(b, draw, t) for t in options)
                for side in (0, 1):
                    x, y = support(b, fixed, w, side)
                    self.assertEqual((1 - w) * x + w * y, score)


if __name__ == "__main__":
    unittest.main()
