"""Score entire pools using the budget modules on the runner’s import path."""

from collections import Counter
from math import fsum
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent

import bridge
from bridge import SELECT, THRESHOLDS, require, table
from rules import masks

GRID = ("Refit", "CountRefit", "Guard", "Count", "Quota", "Length")
SCORES = "mix rule setting development shortlist validation chosen frequency regret"


def evaluate(x, slot, t, refit):
    h, n = x.counts[slot]
    if refit and (not n or h * 64 > n * t):
        return x.views[slot]["Primitive"]
    return x.guard(slot, t)


def variants(pool, pick, diagnostics=True):
    offer = masks(pool, pick)
    for k in ("Count", "Quota"):
        require(offer[k].bit_count() == 3, "wrong extension count")
    for j, x in enumerate(pool.tasks):
        rows = {}
        count = (offer["Count"] >> j) & 1
        quota = (offer["Quota"] >> j) & 1
        bills = {"count_slot": count}

        def add(k, slot, rule, rows=rows, bills=bills):
            rows[k] = rule
            bills[k] = (2160, 3888, 3024, 3888)[slot]

        for k, slot in zip(GRID[:-1], (2, count, 2, count, quota), strict=True):
            add(k, slot, evaluate(x, slot, pick[k], k.endswith("Refit")))
        add("Length", 2, x.views[2][f"L{pick['Length']}"])
        if diagnostics:
            for k in bridge.FIXED:
                add(k, 2, x.views[2][k])
            add("Same", 2, x.guard(2, pick["Refit"]))
            add("SameCount", count, x.guard(count, pick["CountRefit"]))
            t = pick["CountRefit"]
            add("Uniform", 2, evaluate(x, 2, t, True))
            add("Random", int(j < 3), evaluate(x, int(j < 3), t, True))
            add("AtGuard", 2, evaluate(x, 2, pick["Guard"], True))
            for label, slot in (("96", 0), ("192", 3)):
                add("Fit" + label, slot, evaluate(x, slot, pick["Refit"], True))
                add("Old" + label, slot, x.guard(slot, pick["Refit"]))
        yield x, rows, bills


def weight(x, mix):
    if mix == "equal":
        return 1
    if mix == "outer":
        return int(x.band != 4)
    # Common factors cancel. Width cancels the density denominator in each arm.
    return {2: x.hazard - 0.002, 3: 0.0, 4: 0.12 - x.hazard}[x.band]


def columns(pools, mix):
    data = [[[] for _ in THRESHOLDS] for _ in GRID]
    total = 0
    for pool in pools:
        w = [weight(x, mix) for x in pool.tasks]
        total += sum(w)
        for i, t in enumerate(THRESHOLDS):
            rows = list(variants(pool, dict.fromkeys(GRID, t) | {"Length": i}, False))
            for k, bank in zip(GRID, data, strict=True):
                bank[i].append(
                    fsum(a * y[k][0] for a, (_, y, _) in zip(w, rows, strict=True))
                )
    require(total > 0, "empty weighted sample")
    return data, total


def ranking(dev, val, samples):
    def scores(rows, ids):
        return [fsum(map(r.__getitem__, ids)) for r in rows]

    d, v = scores(dev, samples[0]), scores(val, samples[1])
    short = sorted(range(7), key=lambda i: -d[i])[:3]
    return min(short, key=lambda i: (-v[i], i)), short, d, v


def tune(training, repeats=1000):
    rows = [SCORES.split()]
    chosen = {}
    for mix in ("equal", "outer", "triangle"):
        (dev, a), (val, b) = [columns(training[k, "main"], mix) for k in SELECT]
        for k, d, v in zip(GRID, dev, val, strict=True):
            n = len(d[0])
            require(len(v[0]) == n, "selection sizes")
            winner, short, ds, vs = ranking(d, v, (range(n), range(n)))
            if mix == "equal":
                chosen[k] = winner
            rng = Random(424011)
            counts = Counter()
            for _ in range(repeats):
                samples = [[int(n * rng.random()) for _ in range(n)] for _ in range(2)]
                counts[ranking(d, v, samples)[0]] += 1
            for i, t in enumerate(THRESHOLDS):
                rows.append(
                    [
                        mix,
                        k,
                        3 * i if k == "Length" else t,
                        ds[i] / a,
                        int(i in short),
                        vs[i] / b,
                        int(i == winner),
                        counts[i],
                        (vs[winner] - vs[chosen[k]]) / b,
                    ]
                )
    return {
        k: (i if k == "Length" else THRESHOLDS[i]) for k, i in chosen.items()
    }, table(rows)


def settings(pick):
    keys = ("Quota", "Count", "Refit", "Guard", "Length")
    return dict(zip(bridge.ORDER, [pick[k] for k in keys], strict=True))
