"""Rebuild sparse empirical Bellman operators from counted float32 outcomes."""

import math
import struct
from collections import defaultdict
from functools import lru_cache
from itertools import chain

from experiment import TOLERANCE
from records import FIXED, require

BITS = struct.Struct("<I")
SINGLE = struct.Struct("<f")
ZERO = (0.0, ())


def value(bits):
    require(type(bits) is int and 0 <= bits < 2**32, "not a float32 encoding")
    result = SINGLE.unpack(BITS.pack(bits))[0]
    require(math.isfinite(result), "nonfinite replay value")
    return result


def reconstruct(events, menus, count):
    reward = []
    edges = defaultdict(list)
    total = 0
    for next_state, r, d, n in events:
        require(
            type(next_state) is int and 0 <= next_state < len(menus), "successor index"
        )
        require(type(n) is int and n > 0, "outcome count")
        gamma = value(d)
        require(
            0 <= gamma <= 1 and (menus[next_state] or gamma == 0), "terminal discount"
        )
        total += n
        reward.append(value(r) * n)
        if gamma:
            edges[next_state].append(gamma * n)
    require(total == count, "empirical coverage")
    return (
        math.fsum(reward) / count,
        tuple(
            (state, math.fsum(weights) / count)
            for state, weights in sorted(edges.items())
        ),
    )


def tables(cells, menus, end):
    """Use conditional mean rewards and combined successor weights for each backup."""
    require(len(cells) == sum(map(len, menus)), "wrong table dimensions")
    rows = [[], [], []]
    data = iter(cells)
    for menu in menus:
        for table in rows:
            table.append([])
        for _ in menu:
            a, b = next(data)
            for group in (a, b):
                require(
                    len(group) == len({tuple(entry[:3]) for entry in group}),
                    "repeated outcome key",
                )
            for table, observations, size in zip(
                rows, (a, b, chain(a, b)), (end // 2, end // 2, end), strict=True
            ):
                table[-1].append(reconstruct(observations, menus, size))
    return tuple(tuple(tuple(state) for state in row) for row in rows)


@lru_cache(maxsize=1024)
def evaluate(policy, live):
    values = [0.0] * len(policy)
    updated = values.copy()
    for _ in range(256):
        for s, (reward, targets) in enumerate(policy):
            v = reward
            for state, weight in targets:
                v += weight * values[state]
            updated[s] = v
        values, updated = updated, values
    return math.fsum(values) / live


def estimate(kernel, policy):
    actions = iter(policy)
    chosen = tuple(menu[next(actions)] if menu else ZERO for menu in kernel)
    require(next(actions, None) is None, "wrong policy length")
    return evaluate(chosen, len(policy))


@lru_cache(maxsize=64)
def plan(kernel):
    rows = [[] for _ in kernel]
    values = [0.0] * len(kernel)
    updated = values.copy()
    for step in range(256):
        for i, menu in enumerate(kernel):
            if not menu:
                continue
            best = -math.inf
            for reward, targets in menu:
                score = reward
                for state, weight in targets:
                    score += weight * values[state]
                if step == 255:
                    rows[i].append(score)
                best = max(best, score)
            updated[i] = best
        values, updated = updated, values
    return tuple(tuple(row) for row in rows)


def greedy_table(kernel, menus):
    actions = []
    for menu, scores in zip(menus, plan(kernel), strict=True):
        if menu:
            best = max(scores)
            actions.append(next(a for a in menu if best - scores[a] <= TOLERANCE))
        else:
            actions.append(0)
    return actions


def choose(arms, anchor):
    scores = []
    for values in zip(*arms, strict=True):
        scores.append(min(v - row[anchor] for row, v in zip(arms, values, strict=True)))
    best = max(scores)
    require(len(scores) == len(FIXED), "missing mean scores")
    winner = next(
        (i for i, x in enumerate(scores) if x > TOLERANCE and best - x <= TOLERANCE),
        anchor,
    )
    return winner, best
