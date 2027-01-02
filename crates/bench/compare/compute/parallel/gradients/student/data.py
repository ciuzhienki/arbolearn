"""Set up one shared-model pass. The student only sees public features and paid estimates."""

import math
import sys
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

# isort: split
from collect import GROUPS
from records import HIGH, LOW, read, reveal
from simulate import METHODS, reference

# isort: split
import draw
from plans import K, Tape, budget
from positions import Q, expect, factor

NAMES = (*METHODS, "prefix", "dense")
RATES = (0.0003, 0.001, 0.003, 0.01, 0.03)
SEEDS = range(8)


class Example:
    def __init__(self, menu, training=False):
        self.menu = menu
        p = menu.prior
        total = sum(p)
        self.prior = [x / total for x in p]
        entropy = -math.fsum(x * math.log(x) for x in self.prior) / math.log(len(p))
        self.x = [[math.log(x) / 8, x, entropy, menu.root / Q] for x in self.prior]
        self.factors = [factor(q, 1) for q in menu.scores]
        self.w = [a * m for a, m in zip(p, self.factors, strict=True)]
        mass = sum(self.w)
        self.pi = [a / mass for a in self.w]
        if training:
            self.lower = tuple(a * LOW for a in p)
            self.upper = tuple(a * HIGH for a in p)
            self.cost = budget(self.lower, self.upper, K)

    def prefix(self, seed):
        n = math.floor(self.cost)
        frac = self.cost - n
        n += Random(seed).randrange(frac.denominator) < frac.numerator
        p = self.menu.prior
        head = sorted(range(len(p)), key=lambda j: (-p[j], j))[:n]
        prob = self.prior.copy()
        share = sum(p[i] for i in head)
        denom = sum(p) * sum(self.w[i] for i in head)
        for i in head:
            prob[i] = self.w[i] * share / denom
        return prob, n

    def training(self, seed):
        m = self.menu
        key = sha256(b"shared-actor-v1" + m.group.encode() + bytes([seed])).digest()
        tape = Tape(key, "tickets", m.game, len(m.moves))
        packet = draw.plan(self.lower, self.upper, K, tape)
        paid = {i: (self.factors[i], F(m.scores[i], Q)) for i in packet.needs}
        winners = draw.evaluate(packet, {i: self.w[i] for i in paid}, tape)
        labels = reference(m.prior, packet, winners, paid)
        prefix, n = self.prefix(key + b"prefix" + bytes([m.game, m.phase]))
        return self.row([*(labels[k][1:] for k in METHODS), prefix, self.pi]), (
            len(paid),
            n,
            len(self.pi),
        )

    def row(self, labels):
        return {"prior": self.prior, "x": self.x, "labels": labels}


def panels(records):
    keys = reveal()
    panels = {name: read(records, name, key)[0] for name, key in keys.items()}
    train = [Example(r, True) for group in GROUPS[1:] for r in panels[group]]
    valid = [Example(r) for r in panels["validation"]]
    expect(len(valid) == 48 and len(train) == 192, "training split")
    return train, valid


def inputs(train, valid, seed):
    rows, counts = zip(*(root.training(seed) for root in train), strict=True)
    order = list(rows)
    Random(74000 + seed).shuffle(order)
    data = {
        "seed": seed,
        "rates": RATES,
        "training": order,
        "validation": [e.row([e.pi]) for e in valid],
    }
    return data, [sum(v) for v in zip(*counts, strict=True)]
