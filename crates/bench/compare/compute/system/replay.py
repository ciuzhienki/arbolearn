"""Independently reconstruct the sampled successor counts and legal projections."""

from bisect import bisect
from functools import cache

MASK = 2**64 - 1
LAKE = "SFFFFHFHFFFHHFFG"
MENUS = {
    "cliff": (48, [4] * 37),
    "lake": (16, [4] * 11),
    "inventory": (13, [min(5, 13 - s) for s in range(13)]),
}


def words(seed):
    state = []
    for _ in range(4):
        seed = (seed + 0x9E3779B97F4A7C15) & MASK
        x = (seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9 & MASK
        x = (x ^ (x >> 27)) * 0x94D049BB133111EB & MASK
        state.append(x ^ (x >> 31))
    a, b, c, d = state
    while True:
        x = (a + d) & MASK
        yield (((x << 23) | (x >> 41)) + a) & MASK
        c ^= a
        d ^= b
        a ^= d
        b, c = b ^ c, c ^ ((b << 17) & MASK)
        d = ((d << 45) | (d >> 19)) & MASK


def shuffle(items, stream):
    for n in range(len(items), 1, -1):
        while True:
            product = n * next(stream)
            if (product & MASK) >= (2**64 % n):
                j = product >> 64
                items[j], items[n - 1] = items[n - 1], items[j]
                break


def lake_support(s, a):
    r, c = divmod(s, 4)
    next_states = (s - (c > 0), s + 4 * (r < 3), s + (c < 3), s - 4 * (r > 0))
    return tuple(4 if LAKE[next_states[(a + j) % 4]] in "SF" else 0 for j in (-1, 0, 1))


def support(task, s, a):
    if task == "lake":
        return lake_support(s, a)
    return tuple(min(5, 13 - max(s + a - demand, 0)) for demand in range(5))


@cache
def replay(task, seed):
    # Exactly one cliff transition reaches the goal on each sweep.
    if task == "cliff":
        return {n: (147 * n, 588 * n) for n in (384, 768)}
    limits = (1 / 3, 2 / 3) if task == "lake" else (0.1, 0.35, 0.7, 0.9)
    states, menus = MENUS[task]
    stream = words(seed)
    pairs = []
    for state in range(states):
        count = (
            menus[state] if task == "inventory" else (4 if LAKE[state] in "SF" else 0)
        )
        actions = list(range(count))
        shuffle(actions, stream)
        pairs.extend(support(task, state, a) for a in actions)
        # The data generator also fills the off-diagonal feature entries.
        for _ in range(states - 1):
            next(stream)
    live = legal = 0
    result = {}
    for step in range(1, 769):
        shuffle(pairs, stream)
        for row in pairs:
            ticket = ((next(stream) >> 11) + 0.5) / 2**53
            i = bisect(limits, ticket)
            # Fail closed if the exact boundary handler in the Rust sampler could matter.
            if (i and ticket - limits[i - 1] < 1e-12) or (
                i < len(limits) and limits[i] - ticket < 1e-12
            ):
                raise ValueError("ambiguous draw near a sampling boundary")
            live += row[i] > 0
            legal += row[i]
        if step in (384, 768):
            result[step] = (live, legal)
    return result


def dimensions(task):
    inputs, menus = MENUS[task]
    outputs = max(menus)
    parameters = (inputs + 1 + outputs) * 127 + outputs
    empty = 4 + 64 + 3 * 8 + 4 * parameters * 4 + 5 * (4 + 8 * 8)
    states = sum(m > 1 for m in menus)
    pairs = sum(m * (m - 1) // 2 for m in menus)
    full = empty + 5 * parameters * 8 + 2 * states * 8 + pairs * (1 + 16)
    return empty, full


def payload(task, steps, live):
    inputs, menus = MENUS[task]
    floats = len(menus) * (inputs + 127 + 2 * max(menus))
    indices = sum(menus) * steps + live + steps + 1
    parameters = (inputs + 1 + max(menus)) * 127 + max(menus)
    return (floats + parameters) * 4 + indices * 8
