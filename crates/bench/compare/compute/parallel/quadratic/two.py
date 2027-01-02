"""Continuous inner proposals and a two-round outer halving schedule."""

from bisect import bisect_right
from itertools import accumulate
from math import exp, fsum
from typing import NamedTuple

from plant import GAMMA, PARENT, Point, edge, ticket, uniform


class Path(NamedTuple):
    node: Point
    initial: int
    prefix: float = 0.0
    weight: float = 0.0


class Family(NamedTuple):
    arm: int
    n: int
    mid_mask: int
    last_mask: int
    mid_parents: int
    last_parents: int
    mid_ess: float
    last_ess: float
    value: float
    early: float
    shifted: float
    stale: bool
    corrected_stale: bool


def root_key(key, arm, visit, fresh):
    return ticket(key, 3, arm, 0, visit) if fresh and visit else edge(key, arm)


def softmax(xs):
    largest = max(xs)
    weights = [exp(x - largest) for x in xs]
    total = fsum(weights)
    return [w / total for w in weights]


def mix_value(weights, values):
    return fsum(p * q for p, q in zip(softmax(weights), values, strict=True))


def improve(paths, estimates, discount, t):
    # Family weights apply to value estimation only. All slots compete for parents.
    groups = {}
    for p in paths:
        groups.setdefault(p.initial, []).append(p)
    for origin, group in groups.items():
        values = [p.prefix + discount * p.node.value for p in group]
        v = (
            values[0]
            if len(group) == 1
            else mix_value([p.weight for p in group], values)
        )
        estimates[origin] += (v - estimates[origin]) / t


def draw(paths, keys, select):
    weights = softmax([p.weight for p in paths])
    ess = 1 / fsum(p * p for p in weights)
    if select:
        cdf = tuple(accumulate(weights))
        last = max(i for i, w in enumerate(weights) if w)
        parents = [bisect_right(cdf, uniform(k ^ PARENT), hi=last) for k in keys]
        distinct = len(set(parents))
        paths = [paths[i]._replace(weight=0.0) for i in parents]
    else:
        distinct = len(paths)
    live = sum(1 << i for i in {p.initial for p in paths})
    return paths, live, distinct, ess


def diagnostic(early, final, live, beta):
    # Compare only matched identifiers, one vote per surviving family.
    changes = [x - early[i] for i, x in enumerate(final) if live >> i & 1]
    if not changes:
        raise ValueError("no survivors to estimate horizon shift")
    delta = fsum(changes) / len(changes)
    shifted = [x if live >> i & 1 else early[i] + delta for i, x in enumerate(final)]

    def stale(values):
        return not (live >> values.index(max(values)) & 1)

    def value(values):
        return mix_value([beta * x for x in values], values)

    return value(final), value(early), value(shifted), stale(final), stale(shifted)


def inner(model, start, key, stage, arm, n, mode, scale):
    paths = [Path(start, i) for i in range(n)]
    estimates = [0.0] * n
    discount = 1.0
    beta = 10 * scale
    for t in range(1, 9):
        keys = [ticket(key, stage, arm, t, i) for i in range(n)]
        advanced = []
        for p, k in zip(paths, keys, strict=True):
            u = model.sample(p.node, k)
            reward, child = model.advance(p.node, u, k)
            q = reward + GAMMA * child.value
            if mode == "Z":
                change = model.ratio(p.node, u, beta)
            elif mode == "Center":
                change = beta * (q - p.node.value)
            else:
                change = beta * q
            advanced.append(
                Path(child, p.initial, p.prefix + discount * reward, p.weight + change)
            )
        discount *= GAMMA
        paths = advanced
        improve(paths, estimates, discount, t)
        if t % 4 == 0:
            paths, mask, distinct, ess = draw(paths, keys, mode != "Keep")
            if t == 4:
                middle = mask, distinct, ess
                early = estimates.copy()
    values = diagnostic(early, estimates, middle[0], 100 * scale)
    return Family(arm, n, middle[0], mask, middle[1], distinct, middle[2], ess, *values)


def two(model, root, budget, mode, scale, fresh):
    n = (budget - 6) // 16
    active = list(range(4))
    total = [0.0] * 4
    counts = [0] * 4
    families = []
    for stage in (1, 2):
        width = n // len(active)
        for arm in active:
            key = root_key(root.key, arm, stage - 1, fresh)
            reward, start = model.advance(root.state, root.actions[arm], key)
            family = inner(model, start, root.key, stage, arm, width, mode, scale)
            families.append(family)
            total[arm] += width * (reward + GAMMA * family.value)
            counts[arm] += width
        q = [v / c for v, c in zip(total, counts, strict=True)]
        active = sorted(active, key=lambda a: (-q[a], a))[:2]
    return q.index(max(q)), families
