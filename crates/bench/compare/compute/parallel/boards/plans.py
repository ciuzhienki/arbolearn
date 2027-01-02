"""Select successor sets using root information alone. Use the same plans at both widths."""

import hashlib
import sys
from bisect import bisect_right
from fractions import Fraction
from itertools import accumulate
from pathlib import Path

from positions import Q, expect, factor, signed

ROOT = Path(__file__).resolve().parent
REF = ROOT.parent / "drawset"
sys.path.insert(0, str(REF))

# isort: split
import baselines
import draw

for module in (baselines, draw):
    expect(Path(module.__file__).resolve().parent == REF, "unexpected reference module")

BETA = 1
K = 4
ARMS = ("dense", "tickets", "prefix")
GAMES = 16
TURNS = (8, 97, 214)


class Tape:
    """A portable rejection stream. Random bytes from one root never enter another."""

    def __init__(self, key, arm, game, turn):
        self.seed = (
            b"arbolearn-scores-1"
            + key
            + bytes([ARMS.index(arm), game])
            + turn.to_bytes(4, "little")
        )
        self.page = 0
        self.data = memoryview(b"")

    def randrange(self, stop):
        expect(type(stop) is int and 0 < stop < 2**128, "range")
        width = ((stop - 1).bit_length() + 7) // 8 or 1
        end = 1 << (8 * width)
        bound = end // stop * stop
        while True:
            if len(self.data) < width:
                raw = self.seed + self.page.to_bytes(4, "little")
                self.data = memoryview(hashlib.shake_256(raw).digest(1024))
                self.page += 1
            word = int.from_bytes(self.data[:width], "little")
            self.data = self.data[width:]
            if word < bound:
                return word % stop


def sample(weights, rng, count):
    cdf = tuple(accumulate(weights))
    return [bisect_right(cdf, rng.randrange(cdf[-1])) for _ in range(count)]


def budget(lower, upper, k):
    """Rare fallback when a prefix boundary falls inside an integer enclosure."""
    base = sum(lower)
    terms = [
        1 - Fraction(base - a, base - a + b) ** k
        for a, b in zip(lower, upper, strict=True)
    ]
    while len(terms) > 1:
        terms = [sum(terms[j : j + 2]) for j in range(0, len(terms), 2)]
    return terms[0]


def reserve(prior, lower, upper, order, k, bits=96):
    """Bound the budget from both sides before trying a large rational sum."""
    base = sum(lower)
    scale = 1 << bits
    left = right = 0
    for a, b in zip(lower, upper, strict=True):
        floor, remainder = divmod((base - a) ** k * scale, (base - a + b) ** k)
        left += scale - floor - int(bool(remainder))
        right += scale - floor
    mass = sum(prior)
    denom = mass**k
    missed = [(mass - prior[i]) ** k for i in order]
    rows = len(prior) * denom - sum(missed)
    expect(rows * scale <= right * denom, "infeasible backup draws")
    for h, extra in enumerate(missed):
        rows += extra
        if rows * scale > right * denom:
            return h
        if rows * scale > left * denom:
            return baselines.head(prior, k, budget(lower, upper, k))
    return len(prior)


def legal(p):
    return tuple(i for i, x in enumerate(p) if x)


class Job:
    """Prepare the full paid set and expose only its scores to the sampler."""

    def __init__(self, key, arm, game, moves, policy):
        self.arm = arm
        self.game = game
        self.moves = moves
        self.actions = legal(policy)
        prior = self.prior = tuple(policy[i] for i in self.actions)
        self.tape = Tape(key, arm, game, len(moves))
        if arm == "dense":
            self.needs = tuple(range(len(prior)))
            return
        a, b = factor(-Q, BETA), factor(Q, BETA)
        lo, hi = tuple(x * a for x in prior), tuple(x * b for x in prior)
        if arm == "tickets":
            self.plan = draw.plan(lo, hi, K, self.tape)
            self.needs = self.plan.needs
            return
        expect(arm == "prefix", "unknown method")
        order = sorted(range(len(prior)), key=lambda i: (-prior[i], i))
        self.top = order[: reserve(prior, lo, hi, order, K)]
        self.base = sample(prior, self.tape, K)
        self.needs = tuple(sorted(set(self.top).union(self.base)))

    def histories(self):
        return [self.moves + (self.actions[i],) for i in self.needs]

    def finish(self, replies):
        """Return four sampled moves with the original model score of each."""
        values = [signed(white, len(self.moves)) for white, _ in replies]
        q = dict(zip(self.needs, values, strict=True))
        scores = {i: self.prior[i] * factor(x, BETA) for i, x in q.items()}
        if self.arm == "tickets":
            output = draw.evaluate(self.plan, scores, self.tape)
            winners = output.winners
            expect(output.weights == tuple(scores[i] for i in winners), "winner score")
        elif self.arm == "dense":
            winners = sample(scores.values(), self.tape, K)
        else:
            hits = [i in self.top for i in self.base]
            changes = sample((scores[i] for i in self.top), self.tape, sum(hits))
            redraw = iter(changes)
            winners = [
                self.top[next(redraw)] if hit else i
                for hit, i in zip(hits, self.base, strict=True)
            ]
        return {
            "game": self.game,
            "turn": len(self.moves),
            "ids": [self.actions[i] for i in self.needs],
            "q": values,
            "winners": [[self.actions[i], q[i]] for i in winners],
            "tickets": self.plan.tickets if self.arm == "tickets" else 0,
        }


def schedule():
    """Each arm has sixteen appearances per slot at one and one at sixteen."""
    for phase in range(len(TURNS)):
        # Insert the wide request at a different point within the three phases.
        insert = (0, 8, 16)[phase]
        for game in range(GAMES + 1):
            if game == insert:
                for i in range(len(ARMS)):
                    yield phase, list(range(GAMES)), ARMS[(phase + i) % len(ARMS)]
            if game < GAMES:
                # Give both mover colors the same order across a pair of histories.
                pair = game // 2
                start = (pair // 2 + phase) % len(ARMS)
                order = ARMS[start:] + ARMS[:start]
                for arm in order[::-1] if pair % 2 else order:
                    yield phase, [game], arm


def at(phase, game):
    return TURNS[phase] + game % 2
