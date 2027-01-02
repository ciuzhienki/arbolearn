"""Independent inputs, rollout values, and integer first-action labels."""

import hashlib
import json
import sys
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
try:
    from oracle import Stream
    from plan import require
finally:
    sys.path.pop(0)

N = 16
ALL = (1 << N) - 1
DEPOT = (64, 64, 0)
# Use rows of eight bits. The worker stores columns of seven.
COLUMNS = [sum(1 << (8 * y + x) for y in range(6)) for x in range(7)]
LAYOUT = [
    sum(1 << ((y + j * v) * 8 + x + j * u) for j in range(4))
    for x in range(7)
    for y in range(6)
    for u, v in [(1, 0), (0, 1), (1, 1), (-1, 1)]
    if 0 <= x + 3 * u < 7 and y + 3 * v < 6
]


def draw(rng, n):
    while True:
        x, b = divmod(rng.next() * n, 2**64)
        if b >= 2**64 % n:
            return x


def drop(s, a):
    return 1 << ((COLUMNS[a] & (s[0] | s[1])).bit_count() * 8 + a)


def won(x):
    return any(x & k == k for k in LAYOUT)


def legal(s):
    used = s[0] | s[1]
    return [i for i, m in enumerate(COLUMNS) if used & m != m]


def opening(rng):
    for _ in range(100_000):
        p = q = 0
        for _ in range(26):
            allowed = [b for a in legal((p, q)) if not won(p | (b := drop((p, q), a)))]
            if not allowed:
                break
            p, q = q, p | allowed[draw(rng, len(allowed))]
        else:
            acts = legal((p, q))
            if len(acts) >= 4 and all(
                not won(x | drop((p, q), a)) for x in (p, q) for a in acts
            ):
                return p, q
    raise ValueError("quiet opening limit")


def arc(x, y):
    return abs(x[0] - y[0]) + abs(x[1] - y[1])


class World:
    def __init__(self, task, seed):
        self.route = task == "L"
        self.unit = 2**20 if self.route else 1
        rng = Stream(seed)
        if self.route:
            points = []
            while len(points) < N:
                x, y = draw(rng, 128), draw(rng, 128)
                if (x, y) != DEPOT[:2] and all((x, y) != p[:2] for p in points):
                    points.append((x, y, 1 + draw(rng, 9)))
            self.start = (ALL, N)
            self.key = tuple(sorted(points))
            self.d = [[arc(i, j) for j in points] for i in [*points, DEPOT]]
            self.weights = [p[2] for p in points]
        else:
            self.start = self.key = opening(rng)
        self.answers = {}
        self.orders = {}

    def actor(self, s):
        return 0 if self.route else (s[0] | s[1]).bit_count() % 2

    def actions(self, s):
        if self.route:
            return [i for i in range(N) if s[0] >> i & 1]
        return legal(s)

    def step(self, s, a):
        if self.route:
            w = sum(self.weights[i] for i in self.actions(s))
            return (s[0] ^ (1 << a), a), -w * self.d[s[1]][a]
        side = self.actor(s)
        t = list(s)
        t[side] |= drop(s, a)
        return tuple(t), 0

    def terminal(self, s):
        if self.route:
            return 0 if s[0] == 0 else None
        for i, p in enumerate(s):
            if won(p):
                return 1 - 2 * i
        return 0 if not legal(s) else None

    def rank(self, s, rich):
        key = s, rich
        if key not in self.orders:
            self.orders[key] = self._rank(s, rich)
        return self.orders[key]

    def _rank(self, s, rich):
        actions = self.actions(s)
        if self.route:

            def score(a):
                return self.d[s[1]][a] / (self.weights[a] if rich else 1)

            return sorted(actions, key=score), len(actions)
        risk = dict.fromkeys(actions, 1)
        probes = 0
        if rich:
            side = self.actor(s)
            for a in actions:
                t = self.step(s, a)[0]
                probes += 1
                if won(t[side]):
                    risk[a] = 0
                else:
                    for b in legal(t):
                        probes += 1
                        if won(t[1 - side] | drop(t, b)):
                            risk[a] = 2
                            break
        return sorted(actions, key=lambda a: (risk[a], abs(a - 3))), probes

    def priors(self, s, p):
        if p:
            order, count = self.rank(s, True)
            return {a: 16 >> min(i, 4) for i, a in enumerate(order)}, count
        return dict.fromkeys(self.actions(s), 1), 0

    def rollout(self, s, rich):
        key = s, rich
        if key not in self.answers:
            v = self.terminal(s)
            if v is None:
                moves, probes = self.rank(s, rich)
                a = moves[0]
                t, r = self.step(s, a)
                future, path, n = self.rollout(t, rich)
                self.answers[key] = (r + future, (a, *path), n + probes)
            else:
                self.answers[key] = (v, (), 0)
        return self.answers[key]

    def labels(self):
        if self.route:
            return routes(self.d, self.weights)

        @cache
        def minimax(s):
            v = self.terminal(s)
            if v is not None:
                return v
            sign = 1 - 2 * self.actor(s)
            best = -1
            acts = self.actions(s)
            for a in acts:
                if won(s[self.actor(s)] | drop(s, a)):
                    return sign
            for a in sorted(acts, key=lambda a: abs(a - 3)):
                best = max(best, sign * minimax(self.step(s, a)[0]))
                if best == 1:
                    break
            return sign * best

        scores = {
            a: minimax(self.step(self.start, a)[0]) for a in self.actions(self.start)
        }
        minimax.cache_clear()
        return scores


def routes(d, w):
    """Prepend a point to every possible tail in increasing subset order."""
    n = len(w)
    full = (1 << n) - 1
    table = [[0] * n for _ in range(full + 1)]
    mass = [0] * (full + 1)
    points = [() for _ in range(full + 1)]
    for subset in range(1, full + 1):
        tail = subset & (subset - 1)
        j = (subset ^ tail).bit_length() - 1
        mass[subset] = mass[tail] + w[j]
        points[subset] = (j, *points[tail])
        if tail:
            for i in points[subset]:
                rest = subset ^ (1 << i)
                cost, wait, ds = table[rest], mass[rest], d[i]
                table[subset][i] = min(cost[k] + ds[k] * wait for k in points[rest])
    return {i: -table[full][i] - d[n][i] * mass[full] for i in range(n)}


def jobs(salts, stage):
    locked = json.loads((HERE / "commitments.json").read_bytes())
    seen = set()
    for name in ("dev", "validation"):
        salt = bytes.fromhex(salts[name])
        require(
            len(salt) == 16 and hashlib.sha256(salt).hexdigest() == locked[name], "salt"
        )
        for i in range(32):
            for task in "LF":
                attempt = 0
                while True:
                    word = hashlib.sha256(
                        salt + f"promises/{task}/{i}/{attempt}".encode()
                    ).digest()
                    seed = int.from_bytes(word[:8], "little")
                    key = int.from_bytes(word[8:16], "little")
                    identity = (task, World(task, seed).key)
                    if identity not in seen:
                        break
                    attempt += 1
                seen.add(identity)
                if name == stage:
                    yield f"{task} {i} {attempt} {seed} {key}"
        if name == stage:
            return
    raise ValueError(stage)
