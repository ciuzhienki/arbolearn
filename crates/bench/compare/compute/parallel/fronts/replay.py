"""Independent integer scoring, rollout replay, and sampled credit verification."""

from bisect import bisect_right
from functools import cache
from itertools import accumulate
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

ORACLE = SimpleNamespace(
    **run_path(str(Path(__file__).resolve().parents[1] / "segments/oracle.py"))
)
ROOTS = {4: 49 * 48, 32: 32 * 32}
TURNS = {4: 6, 32: 8}
MASK = (1 << 32) - 1


def draw(seed, width, i):
    z = (seed << 32) + (width << 24) + i + 0x9E3779B97F4A7C15
    mask = (1 << 64) - 1
    z &= mask
    z = (0xBF58476D1CE4E5B9 * (z ^ (z >> 30))) & mask
    z = (0x94D049BB133111EB * (z ^ (z >> 27))) & mask
    return (z ^ (z >> 31)) >> 60


@cache
def neighbors(cell):
    y, x = divmod(cell, 7)
    return tuple(
        ((y + j) % 7) * 7 + (x + i) % 7 for j, i in [(-1, 0), (0, 1), (1, 0), (0, -1)]
    )


@cache
def tag():
    pairs = [(p, q) for p in range(49) for q in range(49) if p != q]
    index = dict(zip(pairs, range(len(pairs)), strict=True))
    # Slot -1 is a sentinel with value -16 to award the capture bonus.
    return [
        [(a, index.get((q, a), -1), a in neighbors(q)) for a in neighbors(p)]
        for p, q in pairs
    ]


@cache
def costs():
    def distance(a, b):
        x = abs(a % 8 - b % 8)
        y = abs(a // 8 - b // 8)
        return min(x, 8 - x) + min(y, 4 - y)

    return [
        [
            -8 - 2 * distance(h, a) - 2 * max(0, 3 - distance(p, a)) - 4 * (a == h)
            for a in range(32)
        ]
        for p in range(32)
        for h in range(32)
    ]


class Map:
    def __init__(self, width, seed):
        self.width = width
        self.roots = ROOTS[width]
        self.end = TURNS[width] * self.roots
        self.rows = {}
        if width == 4:
            tiles = self.tiles = [draw(seed, 4, i) % 8 for i in range(49)]
            # The next layer's mover opposes us. Work in the mover's units.
            v = [0] * self.roots + [-16]
            for _ in range(5):
                v = [max(tiles[a] - v[b] for a, b, _ in row) for row in tag()] + [-16]
            self.q = [[tiles[a] - v[b] for a, b, _ in row] for row in tag()]
        else:
            fares = self.fares = [
                [draw(seed, 32, 32 * t + a) for a in range(32)] for t in range(8)
            ]
            # Fold continuation into each destination fare once per location.
            v = [0] * self.roots
            for rewards in fares[:0:-1]:
                adjusted = [
                    list(map(int.__add__, rewards, v[j : j + 32]))
                    for j in range(0, self.roots, 32)
                ]
                v = [
                    max(map(int.__add__, c, adjusted[i % 32]))
                    for i, c in enumerate(costs())
                ]
            self.q = [
                [
                    x + y + v[(i % 32) * 32 + a]
                    for a, (x, y) in enumerate(zip(c, fares[0], strict=True))
                ]
                for i, c in enumerate(costs())
            ]

    def row(self, s):
        if s in self.rows:
            return self.rows[s]
        t, r = divmod(s, self.roots)
        if s == self.end:
            rewards, estimates, children = (
                [0] * self.width,
                [0] * self.width,
                [s] * self.width,
            )
        elif self.width == 32:
            rewards = estimates = list(map(int.__add__, self.fares[t], costs()[r]))
            base = (t + 1) * self.roots + 32 * (r % 32)
            children = [min(self.end, base + a) for a in range(32)]
        else:
            moves = tag()[r]
            rewards = [self.tiles[a] + 16 * (b == -1) for a, b, _ in moves]
            estimates = [
                g if t == 5 or b == -1 else -16 if adjacent else g - 6 * (1 - t % 2)
                for g, (_, b, adjacent) in zip(rewards, moves, strict=True)
            ]
            children = [
                self.end if b == -1 or t == 5 else (t + 1) * self.roots + b
                for _, b, _ in moves
            ]
        actor = t % 2 if self.width == 4 else 0
        values = sorted(estimates, reverse=True)
        ranks = {x: i for i, x in reversed(list(enumerate(values)))}
        levels = [6, 3, 2, 1] if self.width == 4 else [32, 16, 8, 4, 2] + [1] * 27
        weights = (
            [levels[ranks[g]] for g in estimates] if s != self.end else [1] * self.width
        )
        record = (
            actor,
            values[0] * (1 - 2 * actor),
            weights,
            list(accumulate(weights)),
            children,
            [-g for g in rewards] if actor else rewards,
        )
        self.rows[s] = record
        return record


def mix(z):
    z = ((z ^ (z >> 16)) * 0x7FEB352D) & MASK
    z = ((z ^ (z >> 15)) * 0x846CA68B) & MASK
    return z ^ (z >> 16)


def ticket(seed, step, mass):
    key = seed ^ 0xA511E9B3 ^ (((step + 1) * 0x9E3779B9) & MASK)
    skip = (1 << 32) % mass
    for i in range(skip + 1):
        n = mix(key ^ mix(i))
        if n >= skip:
            return n % mass
    raise AssertionError("exhausted a permutation prefix")


def flat(game, root, seed, budget, depth):
    paths = budget // depth
    order = list(range(game.width))
    weights = game.row(root)[2]
    for j in range(paths % game.width):
        best = max(weights[a] for a in order[j:])
        ties = [a for a in order[j:] if weights[a] == best]
        chosen = order.index(ties[ticket(seed, j * depth, len(ties))])
        order[chosen], order[j] = order[j], order[chosen]
    sums = [0] * game.width
    counts = [0] * game.width
    padded = 0
    for i in range(paths):
        initial = order[i % game.width]
        counts[initial] += 1
        s = root
        for j in range(depth):
            padded += s == game.end
            _, _, _, cum, children, rewards = game.row(s)
            a = (
                initial
                if j == 0
                else bisect_right(cum, ticket(seed, depth * i + j, cum[-1]))
            )
            sums[initial] += rewards[a]
            s = children[a]
        sums[initial] += game.row(s)[1]
    winner = None
    for a, n in enumerate(counts):
        if n and (winner is None or sums[a] * counts[winner] > sums[winner] * n):
            winner = a
    return winner, depth, padded, sums[winner] / counts[winner], counts


def credit_shape(game, root, seed, budget):
    # Tree shape depends on the key and priors alone. Recover the number of
    # internal nodes whose outgoing prior row is needed, independent of scale.
    slot = internal = height = padding = 0

    def visit(s, size, level):
        nonlocal slot, internal, height, padding
        pos = slot
        slot += 1
        height = max(height, level)
        if size == 1:
            return None
        internal += 1
        _, _, weights, _, children, _ = game.row(s)
        counts = ORACLE.allocate(weights, size - 1, ORACLE.odd(seed, pos))
        for child, n in zip(children, counts, strict=True):
            if n:
                padding += s == game.end
                visit(child, n, level + 1)
        assert slot == pos + size
        return counts

    row = visit(root, budget + 1, 0)
    return row, height, padding, internal


def credits(game, root, seed, budget, name, answer, policy):
    action, depth, pad, estimate, counts = answer
    if not policy:
        return
    assert len(policy) == game.width and all(0 <= p <= 1 for p in policy)
    assert action == policy.index(max(policy))

    # Layer zero has no incoming edges, so the decimal solver can start at zero.
    class Rows:
        def __len__(self):
            return game.end + 1

        def __getitem__(self, s):
            actor, v, weights, _, children, rewards = game.row(s if s else root)
            edges = [
                (p, n, g / 32)
                for p, n, g in zip(weights, children, rewards, strict=True)
            ]
            return actor, v / 32, edges

    expected = ORACLE.solve(
        ORACLE.Case("fronts", budget, seed, float(name[1:]), Rows())
    )
    n, probs, value, h, idle = expected
    assert (n, h, idle) == (counts, depth, pad)
    assert abs(float(value) * 32 - estimate) < 1e-10
    assert all(abs(p - float(q)) < 1e-10 for p, q in zip(policy, probs, strict=True))
    assert float(max(probs) - probs[action]) < 1e-10
