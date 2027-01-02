"""Replay scheduling without granting the dispatcher access to a future batch."""

import csv
import sys
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "evidence"
search_path = sys.path[:]
sys.path.insert(0, str(SOURCE))
import ledger
import priority

require = ledger.require

sys.path[:] = search_path

TARGETS = (0, 16, 32, 64, 128, 256)


def tables(records):
    """Use actual rational values for the replica and integer ranks for the original."""
    values = {}
    with (records / "trained.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            key = int(r["stage"]), int(r["bin"]), TARGETS.index(int(r["pairs"]))
            values[key] = Fraction(int(r["numerator"]), int(r["denominator"]))
    levels = {x: i for i, x in enumerate(sorted(set(values.values())))}
    ranks = {k: levels[x] for k, x in values.items()}
    with (records / "selected.tsv").open() as f:
        choices = {
            (int(r["cap"]), r["method"]): int(r["pairs"])
            for r in csv.DictReader(f, delimiter="\t")
            if r["selected"] == "1"
        }
    return values, ranks, choices


class Result(NamedTuple):
    mask: int
    moves: int
    partial: int
    pairs: int
    trace: list


def dispatch(public, method, cap, quota, scores):
    """Yield a binding choice. Accept only a completed receipt or an interruption."""
    live = {i: (0, -1) for i in public}
    left, mask, pairs, partial = cap, 0, 0, 0
    trace = []

    def order(i):
        k, group = live[i]
        if method == "round":
            return k, i
        if method == "slot":
            return (i,)
        if method in ("sorted", "quota"):
            return TARGETS[k] >= quota, public[i] if method == "sorted" else 0, i
        affordable = [
            j for j in range(k + 1, 6) if 53 * (TARGETS[j] - TARGETS[k]) <= left
        ]
        if affordable:
            return 0, -scores[k, group, affordable[-1]], public[i], i
        return 1, TARGETS[k + 1] - TARGETS[k], public[i], i

    while live and left > 0:
        slot = min(live, key=order)
        k, group = live[slot]
        receipt = yield slot, k, left
        prefix = slot, k, group, int(len(live) > 1)
        if receipt is None:
            partial, left = left, 0
            trace.append((*prefix, -1))
            break
        paid, accepted, next_group = receipt
        require(0 < paid <= left, "invalid charge")
        require(method == "evidence" or next_group == -1, "private bin")
        left -= paid
        pairs += TARGETS[k + 1] - TARGETS[k]
        trace.append((*prefix, int(accepted)))
        if accepted:
            mask |= 1 << slot
        if accepted or k == 4:
            del live[slot]
        else:
            live[slot] = k + 1, next_group
    return Result(mask, cap - left, partial, pairs, trace)


@lru_cache(maxsize=128)
def classify(batch):
    """Fold the nine outcome cells into five differences before testing the gate."""
    h = batch.counts
    frequencies = (h[6], h[3] + h[7], h[0] + h[4] + h[8], h[1] + h[5], h[2])
    effects = list(enumerate(frequencies, -2))
    net = sum(d * n for d, n in effects)
    squares = sum(d * d * n for d, n in effects)
    if net < 0:
        group = int(net**2 <= squares)
    elif net == 0:
        group = 2
    else:
        group = 2 + int(net**2 >= squares) + int(net**2 >= 4 * squares)
    products = 0
    if net > 0:
        for denom in (64, 32, 16, 8):
            product = 1
            for d, n in effects:
                product *= (denom + 4 * d + 1) ** n
            products += product * (64 // denom) ** batch.n
    return products >= 640 * 64**batch.n, group


def restricted(pool, method, cap, quota, scores):
    public = {i: g.gap for i, g in enumerate(pool) if g.move != g.base}
    run = dispatch(public, method, cap, quota, scores)
    paid = {i: (0, 0) for i in public}
    receipt = None
    low = extra = last_positive = 0
    while True:
        try:
            slot, stage, balance = run.send(receipt)
        except StopIteration as end:
            x = end.value
            return priority.Charge(*x[:4], low, low + extra, x.trace), last_positive
        # The choice is irrevocable before any part of this check is inspected.
        item = pool[slot].checks[stage]
        spent, ns = paid[slot]
        charge = item.steps - spent
        if charge > balance:
            extra = item.ns - ns
            receipt = None
            continue
        passed, group = classify(item)
        low += item.ns - ns
        paid[slot] = item.steps, item.ns
        # This diagnostic readout stays on the reader side of the exchange.
        bit = 1 << slot
        last_positive = (last_positive & ~bit) | (bit if item.net > 0 else 0)
        receipt = charge, passed, group if method == "evidence" else -1


class Cost(NamedTuple):
    steps: int
    ns: int


class Guard:
    """Permit the unchanged play loop to index only the check just chosen."""

    def __init__(self):
        self.allowed = None

    def choose(self, opened, *args):
        self.allowed = None
        slot = self.original(opened, *args)
        self.allowed = slot, opened[slot].stage, args[2]
        return slot

    def __enter__(self):
        self.saved = self.original = priority.choose
        priority.choose = self.choose
        return self

    def __exit__(self, *_):
        priority.choose = self.saved

    def paths(self, pool):
        self.allowed = None
        return [(g.gap, Window(self, i, g)) for i, g in enumerate(pool)]


class Window:
    def __init__(self, guard, slot, game):
        self.guard = guard
        self.slot = slot
        self.active = game.base != game.move
        self.get = game.checks.__getitem__
        self.next = 0
        self.steps = 0

    def __bool__(self):
        return self.active

    def __getitem__(self, k):
        allowed = self.guard.allowed
        require(allowed is not None and self.slot == allowed[0], "unselected slot")
        _, stage, balance = allowed
        if k == stage - 1 and k >= 0 and self.next == stage + 1:
            old = self.get(k)
            return Cost(old.steps, old.ns)
        require(k == stage == self.next and self.active, "unpaid check")
        item = self.get(k)
        charge = item.steps - self.steps
        self.next += 1
        self.steps = item.steps
        return Cost(item.steps, item.ns) if charge > balance else item


def compare(pool, method, cap, quota, scores, ranks):
    ref, last = restricted(pool, method, cap, quota, scores)
    direct = priority.play([(g.gap, g.checks) for g in pool], method, cap, ranks, quota)
    with Guard() as guard:
        guarded = priority.play(guard.paths(pool), method, cap, ranks, quota)
    require(ref == direct == guarded, f"mismatch in {method} at {cap}")
    return ref, last
