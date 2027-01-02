"""Decode paid observations and check every frozen continuation and decision."""

import math
import struct
from dataclasses import dataclass
from fractions import Fraction

from world import require

READS = [a + b for a in "OPEGKV" for b in "NQ"]
FIXED = ["T16", "T4", "R16", "R4", "U16", "V16", "P16", "Q16", "M16", "M4", "W16", "W4"]


def floating(text):
    return struct.unpack(">d", bytes.fromhex(text))[0]


def work(text):
    counters = tuple(map(int, text.split(",")))
    require(len(counters) == 4 and min(counters) >= 0, "work")
    return counters


@dataclass(slots=True)
class Arc:
    action: int
    prior: float
    visits: int
    raw: float
    reward: int
    estimate: int
    actor: int
    complete: bool
    children: list


@dataclass(slots=True)
class Pick:
    actions: dict
    work: tuple
    ns: int
    more: tuple = ()
    leaders: tuple = ()
    scores: dict | None = None

    @property
    def action(self):
        return self.actions["ON"]


def normalized(prior):
    """Use a binary32 quotient as in decision_priors. Every weight is a power of two."""
    mass = sum(prior.values())
    return {
        a: struct.unpack("f", struct.pack("f", x / mass))[0] for a, x in prior.items()
    }


def rank(candidates, values, scale):
    # Fall back to exact operations on the rounded inputs for close scores.
    best = candidates[0]
    for e in candidates[1:]:
        x, y = values[e.action], values[best.action]
        if e.prior == best.prior:
            better = x > y
        elif x == y:
            better = e.prior > best.prior
        else:
            left, right = math.log(e.prior), math.log(best.prior)
            diff = left - right + scale * (x - y)
            if abs(diff) > 1e-10:
                better = diff > 0
            else:
                better = Fraction(scale) * (Fraction(x) - Fraction(y)) > Fraction(
                    right
                ) - Fraction(left)
        if better:
            best = e
    return best.action


def visits(width, budget):
    """Return the multiset of root counts before scoring any candidate."""
    count = [0] * width
    quota = budget // (width - 1).bit_length()
    while budget:
        spend = budget if width == 2 else min(budget, max(1, quota // width) * width)
        for i in range(spend):
            count[i % width] += 1
        width = max(2, width // 2)
        budget -= spend
    return sorted(count)


def leaders(edges):
    n = max(a.visits for a in edges)
    return [a for a in edges if a.visits == n]


class Trace:
    def __init__(self, game, p, v, code, text):
        self.game = game
        self.p, self.v, self.code, self.text = p, v, code, text
        self.pos = self.squares = self.samples = self.sim = self.tests = 0
        self.tail = {}

    def node(self, s, count, root=False):
        value, path, n = self.game.rollout(s, self.v)
        self.tests += n
        self.sim += len(path)
        if not path:
            return value, [], 0
        prior, probes = self.game.priors(s, self.p)
        prior = normalized(prior)
        self.tests += probes
        left = count - int(not root)
        kids = []
        while left:
            row = self.text[self.pos : self.pos + 19]
            require(len(row) == 19, "short tree")
            self.pos += 19
            action, k = int(row[0], 16), int(row[1:3], 16)
            require(action in prior and 0 < k <= left, "tree visit or action")
            x = floating(row[3:]) * self.game.unit
            child, r = self.game.step(s, action)
            forecast, below, size = self.node(child, k)
            if size:
                self.squares += (r + forecast - value) ** 2
                self.samples += 1
            kids.append(
                Arc(
                    action,
                    prior[action],
                    k,
                    x,
                    r,
                    forecast,
                    self.game.actor(child),
                    len(below) == size,
                    below,
                )
            )
            left -= k
        ids = [a.action for a in kids]
        require(
            len(set(ids)) == len(kids)
            and ids == sorted(ids, key=lambda a: (-prior[a], a)),
            "stored order",
        )
        return value, kids, len(prior)

    def choose(self, edges, values):
        scale = math.sqrt(edges[0].visits) / self.sigma
        return rank(edges, values, scale)

    def subtree(self, e):
        # Values on this edge include its reward. Terminal returns keep all visits.
        kids = e.children
        if not kids:
            q = e.reward + e.estimate
            require(e.raw == q, "original leaf")
            return (q,) * 6
        parts = {a.action: self.subtree(a) for a in kids}
        sign = 1 - 2 * e.actor
        n = e.visits - 1
        raw = math.fsum(a.raw * a.visits for a in kids)
        if self.code[0] == "M":
            raw = n * sign * max(sign * a.raw for a in kids)
        elif self.code[0] == "W":
            center = raw / n
            raw = math.fsum(
                sign * a.visits * max(sign * center, sign * a.raw) for a in kids
            )
        self.close(e.raw, e.reward + (e.estimate + raw) / e.visits, "stored backup")
        lead = leaders(kids)
        p = self.choose(lead, {a.action: sign * a.raw for a in lead})
        self.tail[id(e)] = next(a for a in kids if a.action == p)
        mean = (
            e.estimate + sum(parts[a.action][2] * a.visits for a in kids)
        ) / e.visits
        greedy = sign * max(sign * x[3] for x in parts.values())
        keep = sign * max(sign * x[4] for x in parts.values())
        if not e.complete:
            keep = sign * max(sign * keep, sign * e.estimate)
        if self.game.route:
            require(
                keep == max(e.estimate, *(x[4] for x in parts.values())),
                "attainable maximum",
            )
        return e.raw, *[
            e.reward + x
            for x in (parts[p][1], mean, greedy, keep, parts[lead[0].action][5])
        ]

    def close(self, x, y, message):
        require(abs(x - y) <= 2e-12 * self.game.unit, message)

    def check(self, items, b, case_work):
        charge, path, actions, empirical = items
        _, edges, _ = self.node(self.game.start, b, True)
        require(
            len(edges)
            == min(int(self.code[1:]), len(self.game.actions(self.game.start))),
            "root count",
        )
        require(sorted(e.visits for e in edges) == visits(len(edges), b), "halving")
        require(self.pos == len(self.text), "extra tree")
        steps = self.pos // 19
        require(
            case_work == (1 + steps, steps, self.sim, self.tests), "evaluation charges"
        )
        self.sigma = max(
            self.game.unit * 1e-8, math.sqrt(self.squares / (2 * max(1, self.samples)))
        )
        values = {}
        require(len(empirical) == 17 * len(edges), "estimate length")
        for i, e in enumerate(edges):
            block = empirical[17 * i : 17 * (i + 1)]
            require(int(block[0], 16) == e.action, "action")
            recomputed = list(self.subtree(e))
            replay = floating(block[1:]) * self.game.unit
            self.close(recomputed[2], replay, "empirical")
            recomputed[2] = replay
            values[e.action] = (*recomputed, e.reward + e.estimate)
        lead = leaders(edges)
        computed = []
        for i in range(6):
            scores = {a: x[i] for a, x in values.items()}
            computed.extend([self.choose(lead, scores), max(scores, key=scores.get)])
        require(computed == [int(a, 16) for a in actions], "reader choices")
        picks = dict(zip(READS, computed, strict=True))
        if self.game.route:
            first = picks["PN"]
            edge = next(e for e in edges if e.action == first)
            s = self.game.start
            prefix = []
            while edge:
                prefix.append(edge.action)
                s = self.game.step(s, edge.action)[0]
                edge = self.tail.get(id(edge))
            suffix, tail, n = self.game.rollout(s, self.v)
            require(path == "-" + "".join(f"{a:x}" for a in (*prefix, *tail)), "route")
            require(work(charge) == (0, 0, len(tail), n), "route extraction")
            s = self.game.start
            total = 0
            for a in prefix:
                s, r = self.game.step(s, a)
                total += r
            require(total + suffix == values[first][1], "realized frozen line")
        else:
            require(path == "-" and work(charge) == (0,) * 4, "no route")
        return picks, tuple(e.action for e in lead), values


def tree_record(game, items, p, v, b):
    _, code, counts, *rest = items
    base, native, candidate, keep, release, extract = times = tuple(map(int, rest[:6]))
    require(min(times[:5]) > 0 and (extract > 0) == game.route, "times")
    usage = work(counts)
    trace = Trace(game, p, v, code, rest[-1])
    picks, lead, values = trace.check(rest[6:-1], b, usage)
    return Pick(
        picks,
        usage,
        base + native + release,
        (
            base + candidate + release,
            base + keep + release,
            extract,
            *work(rest[6])[2:],
            native,
            candidate,
        ),
        lead,
        values,
    )
