# usage: python3 -BS test_feedback.py
"""Check when to pay for early feedback on offered routes in a finite game."""

import unittest
from fractions import Fraction as F
from functools import cache
from itertools import combinations

MENUS = tuple(combinations(range(8), 2))
WORLDS = ((0, 7), (3, 6), (0, 4), (7, 4), (3, 4), (6, 4))
WEIGHTS = (2, 2, 1, 1, 1, 1)
ALL = (1 << len(WORLDS)) - 1
MASKS = tuple(
    sum(1 << i for i, pair in enumerate(WORLDS) if j in pair) for j in range(8)
)


@cache
def mass(state):
    return sum(w for i, w in enumerate(WEIGHTS) if (state >> i) & 1)


@cache
def plan(b, state, k, rule):
    """Scale the expected payoff by mass(state) * 28**b and retain decisions."""
    if rule in ("count", "prefix") and b < 2 * k:
        raise ValueError("Too few slots to make all required purchases.")
    if not b or not state:
        return 0, ()
    free = rule == "free"
    must = free or (k and (rule == "prefix" or (rule == "count" and b == 2 * k)))
    can = free or (k and b >= 2)
    hold = 0 if must else plan(b - 1, state, k, rule)[0]
    delayed, early = [], []
    for j, mask in enumerate(MASKS):
        hits = mass(state & mask)
        now = hits * 28 ** (b - 1)
        # Maximize value, prefer no fee, then larger immediate gain and lower ID.
        if not must:
            delayed.append((now + hold, 0, hits, -j))
        if can:
            child = b - 1 if free else b - 2
            left = 0 if free else k - 1
            later = sum(
                plan(child, s, left, rule)[0] for s in (state & mask, state & ~mask)
            )
            early.append((now + (1 if free else 28) * later, -1, hits, -j))

    def use(routes):
        moves = tuple(max(routes[a], routes[c]) for a, c in MENUS)
        return sum(move[0] for move in moves), moves

    if not can or must:
        return use(early if must else delayed)
    if rule == "before":
        skip, buy = use(delayed), use(early)
        return buy if buy[0] > skip[0] else skip
    options = [max(pair) for pair in zip(delayed, early, strict=True)]
    if rule == "greedy":
        moves = tuple(
            max(options[a], options[c], key=lambda row: (row[2], row)) for a, c in MENUS
        )
        return sum(move[0] for move in moves), moves
    return use(options)


def value(b, k=2, rule="joint"):
    return F(plan(b, ALL, k, rule)[0], mass(ALL) * 28**b)


def best_count(b, rule):
    scores = [value(b, k, rule) for k in range(min(b // 2, 2) + 1)]
    return max(scores), scores.index(max(scores))


# A separate normalized recurrence uses a list of equally likely outcomes.
DRAW = tuple(
    routes for x, y in ((0, 7), (3, 6)) for routes in ((x, y), (x, y), (x, 4), (4, y))
)


@cache
def ordinary(draw):
    hits = sorted(sum(j in w for w in draw) for j in range(8))
    return F(sum(i * h for i, h in enumerate(hits)), 28 * len(draw))


@cache
def direct(b, draw, timing, rule="joint"):
    """Accept either an optional allowance or fixed purchase indices among plays."""
    if rule == "count" and b < 2 * timing:
        raise ValueError("Too few slots to make all required purchases.")
    if not b or not draw:
        return F(0)
    free = rule == "free"
    if isinstance(timing, tuple):
        must = can = bool(timing) and timing[0] == 0
        remainder = tuple(t - 1 for t in timing if t)
        skip = buy = remainder
    else:
        must = free or (rule == "count" and b == 2 * timing)
        can = free or (b >= 2 and timing > 0)
        skip, buy = timing, 0 if free else timing - 1
    wait = None if must else direct(b - 1, draw, skip, rule)
    if not can:
        return ordinary(draw) + wait
    rewards = []
    child = b - 1 if free else b - 2
    for j in range(8):
        yes = tuple(w for w in draw if j in w)
        no = tuple(w for w in draw if j not in w)
        immediate = F(len(yes), len(draw))
        future = immediate * direct(child, yes, buy, rule) + (1 - immediate) * direct(
            child, no, buy, rule
        )
        if not must and rule != "before":
            future = max(wait, future)
        rewards.append((immediate if rule == "greedy" else 0, immediate + future))
    # In sorted order each route defeats all lower positions.
    score = sum(i * x for i, (_, x) in enumerate(sorted(rewards))) / 28
    return max(score, ordinary(draw) + wait) if rule == "before" else score


@cache
def replay(b, k, state, world):
    """Play the joint rule in one true world. Only paid answers affect the plan."""
    if not b:
        return 0, 0
    score = queries = 0
    for _, flag, _, label in plan(b, state, k, "joint")[1]:
        buy, action = -flag, -label
        hit = action in WORLDS[world]
        mask = MASKS[action]
        new = (state & mask if hit else state & ~mask) if buy else state
        nxt, count = replay(b - 1 - buy, k - buy, new, world)
        score += hit * 28 ** (b - 1) + nxt * 28**buy
        queries += buy * 28 ** (b - 1) + count * 28**buy
    return score, queries


def outcomes(b, k):
    values = [replay(b, k, ALL, w) for w in range(6)]
    stay = F(sum(s for s, _ in values[:2]), 2 * 28**b)
    move = F(sum(s for s, _ in values[2:]), 4 * 28**b)
    uses = sum(w * n for w, (_, n) in zip(WEIGHTS, values, strict=True))
    return stay, move, F(uses, 8 * 28**b)


class Feedback(unittest.TestCase):
    def test_unreachable_count(self):
        with self.assertRaises(ValueError):
            value(3, 2, "count")
        with self.assertRaises(ValueError):
            direct(3, DRAW, 2, "count")

    def test_schedules(self):
        schedules = 0
        for b in range(1, 33):
            for k in range(min(2, b // 2) + 1):
                # k purchases leave b - k plays. Every fixed timing is feasible.
                scores = [direct(b, DRAW, t) for t in combinations(range(b - k), k)]
                schedules += len(scores)
                self.assertEqual(max(scores), value(b, k, "prefix"))
            self.assertEqual(value(b), direct(b, DRAW, 2))
        self.assertEqual(schedules, 5023)

    def test_thresholds(self):
        for b in range(1, 33):
            timed, chosen = best_count(b, "prefix")
            count, number = best_count(b, "count")
            joint = value(b)
            self.assertEqual(chosen, (b >= 10) + (b >= 22))
            self.assertEqual(number, (b >= 9) + (b >= 22))
            before = value(b, 2, "before")
            for gain, threshold in (
                (joint - timed, 8),
                (joint - count, 8),
                (joint - before, 8),
                (before - timed, 12),
                (joint - value(b, 1), 16),
                (joint - value(b, 2, "greedy"), 20),
            ):
                if b < threshold:
                    self.assertEqual(gain, 0)
                else:
                    self.assertGreater(gain, 0)
            self.assertLessEqual(joint, value(b, 0, "free"))
            self.assertLessEqual(value(b, 0, "free"), F(13 * b, 28))

    def test_opening_menus(self):
        old = {0, 3, 6, 7}
        for b in range(1, 33):
            choices = plan(b, ALL, 2, "joint")[1]
            for menu, (_, flag, _, label) in zip(MENUS, choices, strict=True):
                self.assertIn(-label, menu)
                possible = old.intersection(menu)
                buy = bool(possible) and b >= (20 if 4 in menu else 8)
                self.assertEqual(bool(flag), buy)
                if buy:
                    self.assertIn(-label, possible)
                elif 4 in menu:
                    self.assertEqual(-label, 4)

    def test_controls(self):
        for b in (8, 16, 32):
            for rule, k in (("greedy", 2), ("free", 0), ("before", 2), ("joint", 1)):
                self.assertEqual(value(b, k, rule), direct(b, DRAW, k, rule))
            for k in range(3):
                self.assertEqual(value(b, k, "count"), direct(b, DRAW, k, "count"))
        self.assertEqual(value(16), F(14657163845941, 2314037239808))
        self.assertEqual(
            value(32),
            F(69762292929489671348676273446198881, 5160821893381138215757522311053312),
        )

    def test_changed_prior(self):
        self.assertEqual(best_count(8, "prefix"), (value(8, 0), 0))
        self.assertEqual(value(8) - value(8, 0), F(9, 1568))
        stay, move, queries = outcomes(8, 2)
        old, new, _ = outcomes(8, 0)
        self.assertEqual(queries, F(18, 28))
        self.assertEqual((stay - old, move - new), (F(216, 784), F(-207, 784)))
        self.assertEqual((stay - old) / (stay - old + new - move), F(24, 47))
        for b in (8, 16, 32):
            for k in range(3):
                stay, move, queries = outcomes(b, k)
                self.assertEqual((stay + move) / 2, value(b, k))
                self.assertLessEqual(queries, k)

    def test_scores(self):
        for b, row in [
            (
                8,
                "2.928571 2.928571 2.928571 2.928571 2.934311 2.934311 2.934311 3.515619 0.642857",
            ),
            (
                16,
                "5.857143 6.214286 6.331349 6.256241 6.331358 6.334022 6.334022 7.227391 1.186449",
            ),
            (
                32,
                "11.714286 13.159120 13.465041 13.253827 13.188492 13.516409 13.517671 14.655914 1.624980",
            ),
        ]:
            scores = [
                value(b, 0),
                best_count(b, "prefix")[0],
                best_count(b, "count")[0],
                value(b, 2, "before"),
                value(b, 1),
                value(b, 2, "greedy"),
                value(b),
                value(b, 0, "free"),
                outcomes(b, 2)[2],
            ]
            self.assertEqual(" ".join(f"{float(x):.6f}" for x in scores), row)


if __name__ == "__main__":
    unittest.main()
