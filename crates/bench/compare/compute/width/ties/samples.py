"""Verify all counts, model calls, and assignments without using Rust."""

import csv
import gzip
import math
import sys
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "generalize")]

import panels
from oracle import Root, Stream
from plan import DRAWS, require

FIXED = ("w2", "w4", "w8", "w16")
MATCHED = ("perfect", "low", "value", "shift", "random", "direct")
METHODS = (
    "zero",
    "first",
    *FIXED,
    *MATCHED[:-1],
    "ties",
    "direct",
    "one",
    "single",
    "stand",
)
ORDER = (0, 1, 15, 2, 14, 3, 13, 4, 12, 5, 11, 6, 10, 7, 9, 8)


def masses(s):
    # Form each mass from factorials of the beta integral. The denominator is shared by all counts.
    f = math.factorial
    out = []
    for h in range(17):
        top = math.comb(49, 16) * math.comb(16, h) * f(s + h) * f(48 - s - h) * f(33)
        bottom = f(49) * f(s) * f(32 - s)
        require(top % bottom == 0, "nonintegral mass")
        out.append(top // bottom)
    require(sum(out) == math.comb(49, 16), "mass sum")
    return out


def gains():
    weights = [masses(s) for s in range(33)]
    return {
        (a, b): sum(
            x * y * (j - i + b - a)
            for i, x in enumerate(weights[a])
            for j, y in enumerate(weights[b])
            if j - i > a - b
        )
        for a in range(33)
        for b in range(a + 1)
    }


VALUES = gains()
SCALE = 9 / (8 * 50 * math.comb(49, 16) ** 2)
RANGE = (max(VALUES.values()) - min(VALUES[i, i] for i in range(33))) * 4 * SCALE


def assignments(leads, seed):
    ties = [i for i, (a, b) in enumerate(leads) if a == b]
    perfect = [i for i in ties if leads[i][0] == 32]
    m = len(perfect)
    low = sorted(ties, key=leads.__getitem__)[:m]
    value = sorted(range(8), key=lambda i: -VALUES[leads[i]])[:m]
    require(all(VALUES[leads[i]] > 0 for i in value + ties), "unprofitable visit")

    def mask(indices):
        return tuple(2 if i in indices else 0 for i in range(8))

    chosen = mask(low)
    shuffled = list(chosen)
    Stream(seed ^ 0xD1B54A32D192ED03).shuffle(shuffled)
    return {
        "zero": (0,) * 8,
        "first": (0,) * 8,
        **{k: (int(k[1:]),) * 8 for k in FIXED},
        "perfect": mask(perfect),
        "low": chosen,
        "value": mask(value),
        "shift": (*chosen[1:], chosen[0]),
        "random": tuple(shuffled),
        "ties": mask(ties),
        "direct": mask(range(m)),
        "one": (1,) * 8,
        "single": tuple(k // 2 for k in chosen),
        "stand": tuple(int(i < m) for i in range(8)),
    }


class Menu(NamedTuple):
    root: Root
    pick: int
    count: tuple
    hits: tuple
    head: int
    tied: int
    split: bool = False

    def winner(self, k):
        return max(self.root.mean[:k], key=lambda i: self.count[i] + self.hits[i])

    def retain(self, k):
        candidates = self.root.mean[:k]
        return max(
            self.root.mean,
            key=lambda i: (
                (1 + self.count[i] + self.hits[i]) * 34
                if i in candidates
                else (1 + self.count[i]) * 50
            ),
        )


def inputs(lines, seed):
    rng = Stream(seed)
    for _ in range(8):
        mark, key, x, y, estimate, raw = next(lines)
        rates = tuple(rng.uniform() for _ in range(32))
        sampler = Stream(rng.next())
        require(mark == "R" and int(key) == rng.next(), "menu seed")
        q, r = (tuple(map(float, field.split(","))) for field in (x, y))
        draws = tuple(
            tuple(sum(sampler.uniform() < p for _ in range(16)) for p in rates)
            for _ in range(3)
        )
        hits, a, b = draws
        require(hits == tuple(map(int, raw.split(","))), "transition samples")
        for observed, expected in ((q, a), (r, b)):
            require(
                all(
                    abs(v - 9 * h / 16) < 1e-10
                    for v, h in zip(observed, expected, strict=True)
                ),
                "critic samples",
            )
        counts = tuple(i + j for i, j in zip(a, b, strict=True))
        root = Root(0, tuple(9 * p for p in rates), q, r)
        order = sorted(range(32), key=lambda i: -counts[i])
        tied = counts.count(max(counts))
        stored, first, peers = panels.prior.top(root, int(key))
        draw = Stream(int(key))
        while True:
            slot, low = divmod(draw.next() * tied, 2**64)
            if low >= 2**64 % tied:
                break
        pick = order[slot]
        split = order != root.mean or (stored, first, peers) != (pick, order[0], tied)
        root.mean = order
        pair = panels.decision.branches(root, float(estimate), hits)
        head = panels.choice(pair, root, 4, 0.9, None)
        yield Menu(root, pick, counts, hits, head, tied, split)


class Arm(NamedTuple):
    chosen: tuple
    regret: tuple
    widths: tuple
    coverage: int
    ns: int
    assign: int
    readout: int


def check(row, name, widths, menus, signature):
    mark, method, t, s, r, *cells = row
    ns, assign, readout = map(int, (t, s, r))
    require(
        (mark, method) == ("D", name)
        and min(assign, readout) >= 0
        and ns > 0
        and ns >= assign + readout,
        "batch",
    )
    require(sum(widths) or not readout, "readout on zero visits")
    chosen = []
    losses = []
    covered = 0
    for cell, k, menu in zip(cells, widths, menus, strict=True):
        action, n, initial, recurrent, head, *hits = map(int, cell.split(","))
        require(initial == 1 and recurrent == n == 2 * k, "model rows")
        order = menu.root.mean
        require(hits == [menu.hits[i] for i in order[:k]], "inferred payment sample")
        if k == 1:
            expected = menu.retain(k)
            require(head == order[0], "single candidate")
        elif k:
            expected = menu.winner(k)
            require(head == menu.head, "native pair action")
            if name == "perfect":
                require(expected == head, "perfect tie identity")
        else:
            expected = order[0] if name == "first" else menu.pick
            require(head == expected, "zero action")
        require(action == expected, "pooled action")
        chosen.append(action)
        losses.append(menu.root.best - menu.root.truth[action])
        covered += any(
            menu.root.optimal & (1 << i) for i in (order[:k] if k else [action])
        )
    signature.update(("\t".join([method, *cells]) + "\n").encode())
    return Arm(tuple(chosen), tuple(losses), widths, covered, ns, assign, readout)


class Pool(NamedTuple):
    panel: str
    index: int
    fit: int
    table: int
    arms: dict
    ties: tuple
    outside: tuple
    full: tuple
    split: int
    gap: float
    replay: dict


def read(path, jobs, signature):
    require(path.is_file(), f"missing panel at {path}")
    with gzip.open(path, "rt", encoding="ascii") as f:
        lines = csv.reader(f, delimiter="\t")
        tag, t, *v = next(lines)
        require(
            tag == "V" and int(t) > 0 and list(map(int, v)) == list(VALUES.values()),
            "conditional table",
        )
        for panel, index, seed in jobs:
            p, key, i, s, fit, draws = next(lines)
            require(
                (p, key, int(i), int(s)) == ("P", panel, index, seed), "panel identity"
            )
            require(int(fit) > 0 and int(draws) == DRAWS["contracts"], "fit")
            signature.update(f"{key}\t{i}\t{s}\n".encode())
            menus = list(inputs(lines, seed))
            leads = [tuple(sorted(x.count, reverse=True)[:2]) for x in menus]
            widths = assignments(leads, seed)
            arms = {}
            for step in ORDER:
                name = METHODS[(index + step) % len(METHODS)]
                arms[name] = check(next(lines), name, widths[name], menus, signature)
            require(len({sum(arms[k].widths) for k in MATCHED}) == 1, "unequal spend")
            require(
                sum(widths["single"])
                == sum(widths["stand"])
                == sum(widths["low"]) // 2,
                "single cost",
            )
            gap = (
                sum(
                    VALUES[leads[i]] * (int(v > 0) - int(d > 0))
                    for i, (v, d) in enumerate(
                        zip(widths["value"], widths["low"], strict=True)
                    )
                )
                * SCALE
            )
            require(0 <= gap <= RANGE, "invalid conditional gap")
            replay = {}
            for name in (*FIXED, "low", "value", "perfect", "direct"):
                losses = []
                for menu, k in zip(menus, widths[name], strict=True):
                    i = menu.retain(k) if k else menu.pick
                    losses.append(menu.root.best - menu.root.truth[i])
                replay[name] = tuple(losses)
            yield Pool(
                panel,
                index,
                int(fit),
                int(t) if not index else 0,
                arms,
                tuple(x.tied for x in menus),
                tuple(x.pick not in x.root.mean[:2] for x in menus),
                tuple(x.root.best - x.root.truth[x.winner(32)] for x in menus),
                sum(x.split for x in menus),
                gap,
                replay,
            )
        require(next(lines, None) is None, "unexpected records")
