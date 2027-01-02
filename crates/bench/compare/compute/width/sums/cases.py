"""Exact inputs and an independent oracle for the constant-total comparison."""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
from itertools import count, product


def encode(x):
    assert F(float(x)) == x
    return str(float(x))


@dataclass(frozen=True)
class Case:
    n: int
    family: str
    mover: int = 0
    reverse: int = 0
    ends: tuple = ()
    weights: tuple = ()
    prefix: tuple = ()

    def line(self):
        if self.prefix:
            return f"{self.n} D 0 0 4 " + " ".join(map(str, self.prefix))
        total = sum(self.ends[0])
        assert all(sum(v) == total for v in self.ends)
        data = (total, *self.weights, *(x for v in self.ends for x in v))
        return f"{self.n} {self.family} {self.mover} {self.reverse} " + " ".join(
            map(encode, data)
        )


def synthetic(n, family, rows, weights=()):
    for i, rev, scale in product(range(n), (0, 1), (1, F(1, 2))):
        ends = []
        for row in rows:
            v = tuple(scale * x for x in row + (F(1, 16),) * (n - len(row)))
            ends.append(v[-i:] + v[:-i])
        yield Case(n, family, i, rev, tuple(ends), weights)


def panel():
    e = F(1, 2**54)
    for n, d in product(range(3, 6), (e, 4 * e, F(1, 16))):
        yield from synthetic(
            n,
            "S",
            (
                (F(1, 2), 0, F(1, 2)),
                (F(5, 8), F(1, 8) + d / 2, F(1, 4) - d / 2),
                (F(3, 8) - d, F(1, 8) + d, F(1, 2)),
                (F(3, 8) - d, F(1, 4) + d, F(3, 8)),
            ),
        )
    for n, j, d in product(range(2, 6), (1, 2, 3), (-e, 0, e, F(1, 64))):
        r = F(j, 16)
        yield from synthetic(
            n,
            "L",
            ((r, 1 - r), (0, 1), (0, 1), (1, 0)),
            (F(1, 2), F(1, 2) - r - d, r + d),
        )
    for n, left in product(range(2, 5), (4, 6)):
        seen = set()
        for index in count():
            salt = f"sums-v1/{n}/{left}/{index}/"
            edges = sorted(
                range(12), key=lambda i: sha256(f"{salt}{i}".encode()).digest()
            )
            prefix = tuple(edges[:-left])
            state = start(n, prefix)
            if state not in seen:
                seen.add(state)
                yield Case(n, "D", prefix=prefix)
            if len(seen) == 12:
                break


# Two rows of two boxes. Each cycle has two horizontal and two vertical edges.
BOXES = tuple(
    sum(1 << e for e in (a, a + 2, b, b + 1))
    for a, b in ((0, 6), (1, 7), (2, 9), (3, 10))
)


def advance(state, edge):
    mask, scores, turn = state
    bit = 1 << edge
    assert not mask & bit
    gain = sum(bool(box & bit) and (mask | bit) & box == box for box in BOXES)
    points = tuple(s + (gain if i == turn else 0) for i, s in enumerate(scores))
    return mask | bit, points, turn if gain else (turn + 1) % len(scores)


def start(n, prefix):
    state = 0, (0,) * n, 0
    for edge in prefix:
        state = advance(state, edge)
    return state


def decision(mover, edges):
    low = {a: min(v[mover] for v in values) for a, values in edges.items()}
    high = {a: max(v[mover] for v in values) for a, values in edges.items()}
    threshold = max(low.values())
    possible = {a for a in edges if high[a] >= threshold}
    certain = {a for a in edges if all(low[a] >= high[b] for b in edges if a != b)}
    values = frozenset(v for a in possible for v in edges[a] if v[mover] >= threshold)
    return values, possible, certain


def replies(state):
    return {e: solve(advance(state, e)) for e in range(12) if not state[0] & (1 << e)}


@cache
def solve(state):
    mask, scores, turn = state
    if mask == 4095:
        assert sum(scores) == 4
        return frozenset([scores])
    return decision(turn, replies(state))[0]


def lottery(weights, payoffs):
    # Avoid Python's compensated sum for the ordinary binary64 path.
    assert sum(weights) == 1 and list(weights) == sorted(weights, reverse=True)
    mass = 0.0
    for p in weights:
        mass += float(p)
    assert mass == 1.0
    real, ordinary = [], []
    for column in zip(*payoffs, strict=True):
        real.append(sum(p * x for p, x in zip(weights, column, strict=True)))
        value = 0.0
        for p, x in zip(weights, column, strict=True):
            value += float(p) * float(x)
        ordinary.append(F(min(max(column), max(min(column), value * (1 / mass)))))
    return tuple(real), tuple(ordinary)


def oracle(case):
    n, m = case.n, case.mover
    if case.prefix:
        state = start(n, case.prefix)
        mask, scores, m = state
        key = mask
        for x in scores:
            key = key * 16 + x
        key = (key << 9) | (2 << 6) | (2 << 3) | m
        edges = replies(state)
        true = rounded = decision(m, edges)
    else:
        first, second, third, fourth = case.ends
        key = 0
        edges = {0: [first]}
        if case.weights:
            exact, machine = lottery(case.weights, case.ends[1:])
            assert exact[m] == machine[m]
            edges[1] = [exact]
            true = decision(m, edges)
            edges[1] = [machine]
            rounded = decision(m, edges)
        else:
            leaf = decision((m + 2) % n, {0: [third], 1: [fourth]})[0]
            edges[1] = decision((m + 1) % n, {0: [second], 1: leaf})[0]
            true = rounded = decision(m, edges)
            assert true[1] == {0} and edges[1] == {third}
    assert true[1:] == rounded[1:]
    return key, sum(1 << e for e in edges), true, rounded
