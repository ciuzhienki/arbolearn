"""Rebuild a job list, check exact scores, and evaluate direct dispatch."""

import sys
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from oracle import Stream
finally:
    sys.path.pop(0)

N = 12
WORD = 1 << 64
Task = tuple[tuple[int, int, int], ...]


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _draw(stream, count):
    while True:
        slot, low = divmod(stream.next() * count, WORD)
        if low >= WORD % count:
            return slot


@lru_cache(maxsize=256)
def world(seed: int) -> Task:
    """The instance identity excludes the label and all search seeds."""
    _check(type(seed) is int and 0 <= seed < WORD, "job seed")
    stream = Stream(seed)
    spans = [1 + _draw(stream, 100) for _ in range(N)]
    weights = [1 + _draw(stream, 10) for _ in range(N)]
    cap = 2 * sum(spans) // 5
    return tuple(
        (p, w, _draw(stream, cap + 1)) for p, w in zip(spans, weights, strict=True)
    )


def _priorities(seed, play_seed):
    _check(type(play_seed) is int and 0 <= play_seed < WORD, "job play seed")
    tasks = world(seed)
    order = list(range(N))
    Stream(WORD - 1 - play_seed).shuffle(order)
    ratios = [Fraction(w, p) for p, w, _ in tasks]
    return order[0], sorted(order, key=ratios.__getitem__, reverse=True)


def choices(seed: int, play_seed: int) -> tuple[int, int]:
    """Weak and informed first choices without search."""
    weak, ranked = _priorities(seed, play_seed)
    return weak, ranked[0]


def _score(jobs, order):
    total = finish = 0
    for i in order:
        p, w, due = jobs[i]
        finish += p
        total -= w * max(finish - due, 0)
    return total


def wspt(seed: int, play_seed: int) -> tuple[int, dict[int, int]]:
    """Return the direct first job and each forced start's full dispatch score."""
    _, ranked = _priorities(seed, play_seed)
    jobs = world(seed)
    scores = {
        first: _score(jobs, [first, *(i for i in ranked if i != first)])
        for first in range(N)
    }
    return ranked[0], scores


def _solve(jobs):
    # A job placed before a suffix ends exactly when that suffix starts.
    n = len(jobs)
    full = (1 << n) - 1
    start = [sum(p for p, _, _ in jobs)]
    for p, _, _ in jobs:
        start += [t - p for t in start]
    cost = [0] + [sys.maxsize] * full
    first = [-1] * (full + 1)
    scores = [None] * n
    for suffix in range(full):
        available = full ^ suffix
        while available:
            bit = available & -available
            i = bit.bit_length() - 1
            _, w, due = jobs[i]
            candidate = cost[suffix] + w * max(0, start[suffix] - due)
            longer = suffix | bit
            if candidate < cost[longer]:
                cost[longer] = candidate
                first[longer] = i
            if longer == full:
                scores[i] = -candidate
            available -= bit
    for i, value in enumerate(scores):
        order = [i]
        mask = full ^ (1 << i)
        while mask:
            j = first[mask]
            _check(j >= 0 and mask & (1 << j), "invalid job witness")
            order.append(j)
            mask ^= 1 << j
        _check(_score(jobs, order) == value, "job witness disagrees")
    _check(max(scores) == -cost[full], "wrong best job")
    return tuple(scores)


@lru_cache(maxsize=256)
def _answers(seed):
    jobs = world(seed)
    values = _solve(jobs)
    row = ",".join(f"{p}:{w}:{due}" for p, w, due in jobs)
    labels = ",".join(f"{a}:{v}" for a, v in enumerate(values))
    return f"J|{seed}|{row}|{labels}", values


def verify(seed: int, description: str) -> dict[int, float]:
    """Require exact integer labels, legal job order, and matching instance."""
    expected, values = _answers(seed)
    _check(description == expected, "job description, legal actions or labels")
    return {i: float(v) for i, v in enumerate(values)}


def close():
    _answers.cache_clear()
    world.cache_clear()


def _tests():
    from itertools import permutations

    small = ((3, 3, 4), (8, 4, 8), (6, 2, 6), (2, 4, 0), (3, 1, 10), (2, 3, 2))
    brute = [-sys.maxsize] * len(small)
    for order in permutations(range(len(small))):
        brute[order[0]] = max(brute[order[0]], _score(small, order))
    _check(_solve(small) == tuple(brute), "tiny enumeration")
    _check(_solve(((100, 10, 0),) * N) == (-78000,) * N, "upper bound and ties")
    challenge = ((1, 10, 3), (2, 9, 2)) + ((1, 1, 0),) * 10
    scores = _solve(challenge)
    _check(max(scores) == scores[1] == scores[0] + 9, "priority reversal")
    text, values = _answers(77)
    _check(choices(77, 32) == (2, 4), "tie order")
    _check(values[2] == -5756 and values[4] == -5827, "independent labels")
    verified = verify(77, text)
    action, dispatch = wspt(77, 32)
    _check(
        action == 4 and all(verified[i] >= v for i, v in dispatch.items()), "dispatch"
    )
    for wrong in (
        text + " ",
        text.replace("J|77|", "J|78|"),
        text.replace("2:-5756", "2:-5755"),
    ):
        try:
            verify(77, wrong)
        except ValueError:
            continue
        raise AssertionError("accepted invalid job labels")
    close()


if __name__ == "__main__":
    _tests()
