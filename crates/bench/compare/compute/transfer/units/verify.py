"""Reconstruct controlled transitions and all backups from the support masks."""

import math
from dataclasses import dataclass

from search import ARMS

WEIGHTS = (0.0, 0.5, 1.0, 2.0, 4.0, None)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y):
    require(math.isclose(x, y, abs_tol=3e-14, rel_tol=3e-14), f"mismatch {x} {y}")


class Model:
    def __init__(self, code, terrain, stride):
        self.sites = bytes.fromhex(code)
        self.wet = terrain == "wet"
        self.stride = stride
        self.eighths = (5 if stride == 3 else 6) if self.wet else 8
        self.old = self.sweep(1, 6 if self.wet else 8, 2)
        self.best = list(map(max, self.old))
        self.log_odds = math.copysign(
            math.log(3), 1 if self.old[0][1] > self.old[0][0] else -1
        )
        self.score = self.sweep(stride, self.eighths, 56)[0]

    def step(self, s, a, stride):
        sign = 1 if a != (self.sites[s] // 128) else -1
        return (s + sign * stride) % 13

    def sweep(self, stride, p, depth):
        # Value units are 1 / (256 * d). Each sweep multiplies d by 16.
        successors = [
            (self.step(i, 0, stride), self.step(i, 1, stride)) for i in range(13)
        ]
        values = [0] * 13
        d = 1
        for _ in range(depth):
            x = [2 * (v % 128) * d + y for v, y in zip(self.sites, values, strict=True)]
            q = [
                (p * x[a] + (8 - p) * x[b], p * x[b] + (8 - p) * x[a])
                for a, b in successors
            ]
            d *= 16
            values = list(map(max, q))
        return [(a / (256 * d), b / (256 * d)) for a, b in q]

    def initial(self, s, a):
        j = self.step(s, a, self.stride)
        return (self.sites[j] % 128) / 256 + 0.5 * self.best[j]

    def one(self):
        a, b = self.initial(0, 0), self.initial(0, 1)
        p = self.eighths / 8
        return a * p + b * (1 - p), b * p + a * (1 - p)


@dataclass(frozen=True)
class Record:
    played: int
    trace: str
    scale: float
    policy: float
    one: tuple
    q: tuple
    values: tuple


def parse(line, key, arm):
    cols = line.split()
    require(len(cols) == 28, "incomplete search record")
    require(tuple(cols[:8]) == (*key, "std", "0", arm), "unexpected search order")
    scale, policy, *scores = map(float, cols[10:])
    rows = tuple(zip(scores[::2], scores[1::2], strict=True))
    return Record(int(cols[8]), cols[9], scale, policy, rows[0], rows[1], rows[2:])


def margin(model, q, slope):
    return model.log_odds + slope * (q[1] - q[0])


def choose(model, q, slope):
    return int(margin(model, q, slope) > 0)


class Reader:
    def __init__(self, model, trace):
        self.model = model
        self.trace = iter(trace)
        self.deltas = []
        self.steps = 0

    def descend(self, site, weather=None):
        game = self.model
        mask = next(self.trace, None)
        require(mask in ("0", "1", "2", "3"), "malformed node")
        head = game.best[site] if weather is None else game.old[site][weather]
        if mask == "0":
            return 1, (head,) * len(WEIGHTS), []
        children = []
        for bit in range(2):
            if not int(mask) & (1 << bit):
                continue
            if game.wet and weather is None:
                initial = game.old[site][bit]
                n, values, _ = self.descend(site, bit)
            else:
                a = bit if weather is None else weather ^ bit
                dest = game.step(site, a, game.stride)
                reward = (game.sites[dest] % 128) / 256
                initial = reward + game.best[dest] / 2
                n, later, _ = self.descend(dest)
                values = tuple(reward + v / 2 for v in later)
                self.steps += 1
            self.deltas.append((initial - game.best[site]) ** 2)
            mass = (
                n
                if weather is None
                else (game.eighths if not bit else 8 - game.eighths)
            )
            children.append((n, mass, values))
        below = sum(n for n, _, _ in children)
        mass = sum(m for _, m, _ in children)
        if weather is not None:
            successes = children[0][0] if int(mask) & 1 else 0
            require(abs(successes - below * game.eighths / 8) <= 0.5, "chance visits")
        totals = []
        for i, w in enumerate(WEIGHTS):
            votes = int(mask != "3") if w is None else w
            # Use a convex mixture of child and head values instead of the Rust accumulation order.
            m = math.fsum(q[i] * n / mass for _, n, q in children)
            totals.append(m + (head - m) * (votes / (below + votes)))
        return below + 1, tuple(totals), children

    def check(self, record, n, arm):
        game = self.model
        nodes, _, children = self.descend(0)
        require(next(self.trace, None) is None and nodes == n + 1, "wrong search size")
        require(
            len(children) == 2 and all(x[0] == n // 2 for x in children), "root quotas"
        )
        require(len(self.deltas) == n, "prediction count")
        scale = math.sqrt(n // 2) / max(
            math.sqrt(math.fsum(self.deltas) / (2 * n)), 1e-8
        )
        close(scale, record.scale)
        for pair, guess in zip(
            zip(*[c[2] for c in children], strict=True), record.values, strict=True
        ):
            for a, b in zip(pair, guess, strict=True):
                close(a, b)
        for a, b in zip(game.one(), record.one, strict=True):
            close(a, b)
        for a, b in zip(record.values[ARMS.index(arm)], record.q, strict=True):
            close(a, b)
        require(record.played == choose(game, record.q, record.scale), "played action")
        odds = margin(game, record.q, record.scale)
        e = math.exp(-abs(odds))
        probability = (1 if odds <= 0 else e) / (1 + e)
        close(probability, record.policy)
        return self.steps


def collapse(game, weight):
    """Post hoc identity for eight calls and 3/4 success. No action needs a second physical move."""
    require(game.wet and game.eighths == 6, "outside the eight-call calculation")
    x, y = game.initial(0, 0), game.initial(0, 1)
    head = game.best[0]
    # Each root action has one stale afterstate, two different arrivals, and an exactly zero residual.
    delta = game.old[0] + (x, y, x, y)
    rms = math.sqrt(math.fsum((d - head) ** 2 for d in delta) / 16)
    w = 0 if weight is None else weight
    q = tuple(
        (w * p + 3 * r) / (w + 3) for p, r in zip(game.old[0], game.one(), strict=True)
    )
    return 2 / max(rms, 1e-8), q


def check_collapse(game, record, arm):
    # In each three-visit afterstate, the more likely outcome has one outgoing edge to its best predicted action.
    def block(choice):
        j = game.step(0, choice, game.stride)
        return "3200" if game.old[j][1] > game.old[j][0] else "3100"

    require(record.trace == "3" + block(0) + block(1), "unexpected weather subtree")
    scale, expected = collapse(game, WEIGHTS[ARMS.index(arm)])
    require(scale == record.scale, "slope from six informative rows")
    for x, y in zip(record.q, expected, strict=True):
        require(abs(x - y) <= 2**-53, "eight-visit identity")
    if arm in ("zero", "covered"):
        require(record.q == record.one, "one-step Q identity")
    require(choose(game, expected, scale) == record.played, "shortcut action")
