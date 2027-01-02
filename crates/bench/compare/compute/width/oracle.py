"""Independent state draws, Bellman labels, and shortlist reconstruction."""

import math
import struct
from dataclasses import dataclass
from functools import cache

from plan import POOL, WIDTHS, require

WORD = 2**64 - 1
BOARDS = {
    "lake": "SFFFFHFHFFFHHFFG",
    "lake8": ("SFFFFFFFFFFFFFFFFFFHFFFFFFFFFHFFFFFHFFFFFHHFFFHFFHFFHFHFFFFHFFFG"),
    "cliff": "." * 37 + "H" * 10 + "G",
}


class Stream:
    """Reconstruct the library generator without calling the model."""

    def __init__(self, seed):
        self.words = []
        for _ in range(4):
            seed = (seed + 0x9E3779B97F4A7C15) & WORD
            x = (seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9 & WORD
            x = (x ^ (x >> 27)) * 0x94D049BB133111EB & WORD
            self.words.append(x ^ (x >> 31))

    def next(self):
        a, b, c, d = self.words
        v = (a + d) & WORD
        value = (((v >> 41) | (v << 23)) + a) & WORD
        self.words = [
            a ^ d ^ b,
            b ^ c ^ a,
            c ^ a ^ ((b << 17) & WORD),
            (((d ^ b) << 45) | ((d ^ b) >> 19)) & WORD,
        ]
        return value

    def uniform(self):
        return min(((self.next() >> 11) + 0.5) / 2**53, 1.0 - 2**-53)

    def shuffle(self, items):
        for n in range(len(items), 1, -1):
            while True:
                i, low = divmod(self.next() * n, 2**64)
                if low >= 2**64 % n:
                    break
            items[n - 1], items[i] = items[i], items[n - 1]


@cache
def grid(task):
    board = BOARDS[task]
    cliff = task == "cliff"
    cols = 12 if cliff else math.isqrt(len(board))
    rows = len(board) // cols
    moves = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    if cliff:
        moves.reverse()
    paths = {}
    for i, tile in enumerate(board):
        if tile in "HG":
            continue
        paths[i] = []
        for dr, dc in moves:
            r, c = divmod(i, cols)
            end = (
                (r + dr) * cols + (c + dc)
                if 0 <= r + dr < rows and 0 <= c + dc < cols
                else i
            )
            if cliff and board[end] == "H":
                paths[i].append((36, -100))
            elif cliff:
                paths[i].append((end, -1))
            else:
                paths[i].append((end, int(board[end] == "G")))
    values = [0.0] * len(board)
    for _ in range(500):
        residual = 0.0
        table = {}
        for state, outcomes in paths.items():
            pay = [reward + 0.9 * values[end] for end, reward in outcomes]
            scores = tuple(
                (pay[a - 1] + pay[a] + pay[(a + 1) % 4]) / 3 for a in range(4)
            )
            estimate = max(scores)
            table[state] = scores
            residual = max(residual, abs(estimate - values[state]))
            values[state] = estimate
        if residual <= 1e-13:
            return table
    raise ValueError("grid reference did not converge")


def inventory(weights):
    """Find the best order level by a suffix maximum. Ordering above capacity always costs more."""

    size = 24
    price = 0.45 / 23
    demand = [(w / sum(weights), units) for w, units in zip(weights, (4, 11, 20))]
    values = [0.0] * size
    for _ in range(500):
        proceeds = []
        for stock in range(size):
            total = 0.0
            for p, d in demand:
                sold = min(stock, d)
                left = stock - sold
                total += p * ((sold - 0.12 * left) / 23 + 0.9 * values[left])
            proceeds.append(total)
        best = -math.inf
        updated = [0.0] * size
        for stock in reversed(range(size)):
            best = max(best, proceeds[stock] - price * stock)
            updated[stock] = best + price * stock
        if max(abs(a - b) for a, b in zip(updated, values)) <= 1e-13:
            return {
                s: tuple(
                    proceeds[min(23, s + order)] - price * order
                    for order in range(size)
                )
                for s in range(size)
            }
        values = updated
    raise ValueError("stock reference did not converge")


def roots(task, seed):
    stream = Stream(seed)
    if task == "contracts":
        for _ in range(POOL):
            scores = tuple(9 * stream.uniform() for _ in range(WIDTHS[task]))
            stream.next()
            yield 0, stream.next(), scores
        return
    table = (
        inventory([0.1 + stream.uniform() for _ in range(3)])
        if task == "stock"
        else grid(task)
    )
    states = list(table)
    stream.shuffle(states)
    stream.next()
    for state in states[:POOL]:
        yield state, stream.next(), table[state]


def mask(order, k):
    return sum(1 << i for i in order[:k])


def standardized(q):
    mean = sum(q) / len(q)
    std = math.sqrt(sum((x - mean) ** 2 for x in q) / len(q))
    return tuple((x - mean) / std if std > 0 else 0.0 for x in q)


def prior_order(q):
    weights = [math.exp(x) for x in standardized(q)]
    peak = max(weights)
    rounded = [struct.unpack("f", struct.pack("f", x / peak))[0] for x in weights]
    return sorted(range(len(q)), key=lambda i: -rounded[i])


def entropy_width(q, r):
    z = sorted(standardized(q), reverse=True)
    weights = [math.exp(x) for x in z]
    total = sum(weights)
    entropy = -sum(w / total * math.log(w / total) for w in weights)
    best, second = sorted(q, reverse=True)[:2]
    scale = max(1e-9, max(abs(a - b) for a, b in zip(q, r)))
    gap = min(z[0] - z[1], (best - second) / scale)
    return min(len(q), max(2, math.ceil(math.exp(entropy) / (1 + gap))))


def plausible(q, r):
    lower = max(min(x, y) for x, y in zip(q, r))
    delta = max((max(q + r) - min(q + r)) / 4, 1e-9)
    return {i for i, (x, y) in enumerate(zip(q, r)) if max(x, y) >= lower - delta}


@dataclass
class Root:
    state: int
    truth: tuple
    q: tuple
    r: tuple

    def __post_init__(self):
        self.n = len(self.truth)
        self.best = max(self.truth)
        self.span = self.best - min(self.truth)
        self.optimal = sum(
            1 << i for i, x in enumerate(self.truth) if self.best - x <= 1e-9
        )
        self.order = prior_order(self.q)
        self.mean = prior_order(tuple(0.5 * (x + y) for x, y in zip(self.q, self.r)))
        eligible = plausible(self.q, self.r)
        self.ambiguous = len(eligible) > 1
        self.eligible = max(2, len(eligible))
        self.entropy = entropy_width(self.q, self.r)
        self.joint = max(
            self.eligible, math.ceil(math.sqrt(self.entropy * self.eligible))
        )
        self.menu = sorted(range(self.n), key=lambda i: (i not in eligible, -self.q[i]))
        self.forecast_range = max(self.q) - min(self.q)
        self.masks = {
            (mean, k): mask(order, k)
            for mean, order in [(False, self.order), (True, self.mean)]
            for k in (2, 4, 8, 16, 32)
        }

    @classmethod
    def read(cls, raw, reference):
        state, seed, exact = reference
        label, recorded_state, recorded_seed, q, r, truth = raw
        require(
            label == "R"
            and int(recorded_state) == state
            and int(recorded_seed) == seed,
            "state or search seed mismatch",
        )
        data = [tuple(map(float, field.split(","))) for field in (q, r, truth)]
        for row in data:
            require(
                len(row) == len(exact) and all(map(math.isfinite, row)),
                "invalid forecast",
            )
        require(
            all(abs(x - y) < 1e-10 for x, y in zip(data[2], exact)),
            "reference Q mismatch",
        )
        return cls(state, data[2], data[0], data[1])

    def plan(self, method, budget):
        fixed = fixed_plan(method)
        if fixed:
            mean, rule, cap, horizon = fixed
            return rule, horizon, self.masks[mean, cap], min(self.n, cap)
        k = min(16, self.n)
        if method in {"adaptive", "drawn-adaptive"}:
            k = max(
                i for i in range(1, self.n + 1) if i * (i - 1).bit_length() <= budget
            )
        if method == "entropy":
            k = self.entropy
        if method == "uncertain":
            k = self.eligible
        if method in {"joint", "bounded"}:
            k = self.joint
        rule = (
            "reg"
            if method in {"joint", "bounded", "allocation"} and self.ambiguous
            else "track"
        )
        horizon = 0
        if method in {"depth", "bounded"}:
            horizon = min(8, max(4, math.ceil(budget / k))) if self.ambiguous else 2
        order = self.menu if method in {"uncertain", "joint", "bounded"} else self.order
        return rule, horizon, None if method.startswith("drawn") else mask(order, k), k


@cache
def fixed_plan(method):
    if not method[-1].isdigit():
        return None
    rule, k, horizon = method.removeprefix("mean-").split("-")
    return method.startswith("mean-"), rule, int(k), int(horizon)
