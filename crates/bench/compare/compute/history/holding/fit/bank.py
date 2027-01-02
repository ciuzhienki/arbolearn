"""Independent paired banks and exact policy returns for the 11 live lake states."""

import hashlib
import itertools
import math
import struct
import sys
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
sys.path.insert(0, str(HERE.parent))
from operator_q import backup, model, require, solve
from screen import environment, policy_iteration

sys.path.pop(0)
__all__ = ["require"]

LIVE = (0, 1, 2, 3, 4, 6, 8, 9, 10, 13, 14)
BUDGETS = (8, 64)
ENDS = (192, 768)
OPTIONS = (144, 192, 240, 288, 576, 768, 960, 1152)
ARMS = ("D", "I", "H14", "H100", "R", "G", "D2", "S")
RATES = (0.001, 0.004, 0.016)
HISTORIES = 8
PERMS = tuple(itertools.permutations(range(4)))
EPS = 1e-10


def digest(path):
    require(path.is_file() and not path.is_symlink(), "missing or indirect file")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(root, paths):
    return "".join(f"{digest(root / p)}  {p}\n" for p in paths)


def seeds():
    header, *lines = (HERE / "seeds.tsv").read_text().splitlines()
    require(header == "history\tseed" and len(lines) == HISTORIES, "history count")
    keys = []
    for index, line in enumerate(lines):
        number, key = line.split("\t")
        k = bytes.fromhex(key)
        require(
            int(number) == index and k.hex() == key and len(k) == 32 and k not in keys,
            "seed",
        )
        keys.append(k)
    return keys


def draw(key, name):
    return hashlib.shake_256(b"holding.fit.1/" + name.encode() + b"/" + key)


def tickets(key, name, size, n):
    stream = draw(key, name)
    ceiling = (256 // size) * size
    width = 2 * n
    while True:
        codes = [x % size for x in stream.digest(width) if x < ceiling]
        if len(codes) >= n:
            return codes[:n]
        width *= 2


def uniform(key, name, n):
    words = struct.unpack(f"<{n}Q", draw(key, name).digest(n * 8))
    return [(x >> 11) / (1 << 53) for x in words]


def step(s, d):
    y, x = divmod(s, 4)
    a, b = ((-1, 0), (0, 1), (1, 0), (0, -1))[d]
    nxt = min(3, max(0, y + b)) * 4 + min(3, max(0, x + a))
    return LIVE.index(nxt) if nxt in LIVE else 12 if nxt == 15 else 11


@dataclass
class Case:
    index: int
    features: list
    initial: list
    order: list
    bank: list

    def packed(self, n):
        features = [z for state in self.features for z in state]
        ids = bytes(a for actions in self.order for a in actions)
        return (
            bytes([self.index, n])
            + ids
            + struct.pack("<852d", *features, *self.initial)
            + b"".join(row[:n] for row in self.bank)
        )

    @property
    def tag(self):
        return hashlib.sha256(self.packed(64)).hexdigest()


def case(index, key):
    order = [PERMS[i] for i in tickets(key, "actions", 24, 11)]
    feat = uniform(key, "features", 11 * 16)
    features = [
        [1.0 if j == s else feat[i * 16 + j] / 4 - 0.125 for j in range(16)]
        for i, s in enumerate(LIVE)
    ]
    init = iter(uniform(key, "weights", 640))
    weights = []
    for m, k in ((16, 32), (32, 4)):
        bound = math.sqrt(6 / (m + k))
        weights.extend((next(init) * 2 - 1) * bound for _ in range(m * k))
        weights.extend([0.0] * k)
    samples = iter(tickets(key, "events", 3, 44 * 64))
    bank = [
        bytes(step(s, (a + next(samples) - 1) % 4) for _ in range(64))
        for s in LIVE
        for a in range(4)
    ]
    return Case(index, features, weights, order, bank)


@cache
def lake():
    exact = environment(0)
    result = [None] * len(LIVE)
    for i, s in enumerate(LIVE):
        menu = []
        for a, r in enumerate(exact[s]):
            draws = [step(s, d % 4) for d in (a - 1, a, a + 1)]
            converted = {LIVE.index(j): p for j, p in r.other}
            require(
                r.reward == F(draws.count(12), 3)
                and r.d == F(33, 100) * draws.count(i)
                and converted
                == {
                    j: F(33, 100) * draws.count(j)
                    for j in set(draws)
                    if j < 11 and j != i
                },
                "compressed row",
            )
            menu.append(
                r.__class__(
                    r.reward,
                    r.d,
                    tuple(sorted(converted.items())),
                    r.draws,
                    r.loops,
                    r.paid_loops,
                )
            )
        result[i] = tuple(menu)
    return tuple(result)


@cache
def value(policy):
    return solve(lake(), policy)[0]


@cache
def endpoints():
    top, _ = policy_iteration(lake(), lambda p: solve(lake(), p))
    return float(value(None)), float(top[0])


def bank_model(c, n):
    entries = []
    for i in range(11):
        rows = {
            a: [(j, int(j == 12), j >= 11) for j in c.bank[4 * i + a][:n]]
            for a in range(4)
        }
        entries.append((range(4), rows))
    return model(entries)


def direct(c, n):
    mdp = bank_model(c, n)
    top, _ = policy_iteration(mdp, lambda p: solve(mdp, p))
    actions = []
    for i, menu in enumerate(mdp):
        scores = backup(i, menu, top, False)
        actions.append(max(c.order[i], key=scores.__getitem__))
    policy = tuple(actions)
    require(solve(mdp, policy) == top, "unverified empirical policy")
    return policy


def choose(order, scores):
    return tuple(
        max(actions, key=scores[i * 4 : i * 4 + 4].__getitem__)
        for i, actions in enumerate(order)
    )


def pack(policy):
    return sum(a << (2 * i) for i, a in enumerate(policy))


def order(index):
    codes = list(itertools.product(ARMS, range(3)))
    start = 7 * index % len(codes)
    return codes[start:] + codes[:start]


def ends(arm):
    return OPTIONS if arm in ARMS[:4] else ENDS
