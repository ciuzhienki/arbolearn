"""Assign exact action values only after the sampler has finished both panels."""

from fractions import Fraction
from functools import cache
from typing import NamedTuple

from plan import SQUARES, box_step, check


class Label(NamedTuple):
    actions: dict
    scale: int

    def loss(self, pick):
        return max(self.actions.values()) - self.actions[pick]

    def gain(self, first, second):
        return self.actions[first] - self.actions[second]


def maintenance(state, horizon=20):
    damage, repair, reset, low, high = state
    weights = (low, 8 - low - high, high)
    # Integer numerator over a common denominator for all possible chance histories.
    values = [0] * 8
    for depth in range(horizon):
        unit = 8**depth
        q = []
        for old in range(8):
            row = {}
            for a, (new, fee) in enumerate(
                ((old, 0), (max(0, old - 2), repair), (0, reset))
            ):
                continuation = sum(
                    w * values[min(7, new + i)] for i, w in enumerate(weights)
                )
                row[a] = (28 - 3 * new - fee) * unit + continuation
            q.append(row)
        values = list(map(max, (r.values() for r in q)))

    # A separate formulation uses exact fractions and enumerates all eight tickets.
    @cache
    def future(left, current):
        if left == 0:
            return 0
        return max(action(left, current, a) for a in range(3))

    def action(left, current, a):
        after = max(0, current - (0, 2, 7)[a])
        child = sum(
            future(left - 1, min(7, after + (i >= low) + (i >= 8 - high)))
            for i in range(8)
        )
        return 28 - (0, repair, reset)[a] - 3 * after + Fraction(child, 8)

    for a, v in q[damage].items():
        check(action(horizon, damage, a) * unit == v, "Maintenance label")
    future.cache_clear()
    return Label(q[damage], 28 * horizon * unit)


def boxes(state):
    remaining = {i for i in range(24) if not (state[0] >> i) & 1}
    mover = state[3]

    @cache
    def play(board):
        if board[0] == 2**24 - 1:
            return board[1 + mover]
        choose = max if board[3] == mover else min
        return choose(
            play(box_step(board, i)) for i in remaining if not (board[0] >> i) & 1
        )

    q = {a: play(box_step(state, a)) for a in remaining}
    play.cache_clear()

    # A score-free recursion counts only new boxes for the side about to play.
    @cache
    def open_boxes(mask):
        return sum(bool(square & mask) for square in SQUARES)

    @cache
    def best(mask):
        return max((points(mask, i) for i in remaining if (mask >> i) & 1), default=0)

    def points(mask, i):
        child = mask - (1 << i)
        taken = open_boxes(mask) - open_boxes(child)
        return taken + best(child) if taken else open_boxes(mask) - best(child)

    mask = (2**24 - 1) ^ state[0]
    for a, v in q.items():
        check(v == state[1 + mover] + points(mask, a), "Boxes label")
    return Label(q, 9)


def labels(data):
    result = {}
    for panel, job in data:
        key = panel, job.task, job.index
        if key not in result:
            solver = boxes if job.task == "Boxes" else maintenance
            result[key] = solver(job.state)
    return result
