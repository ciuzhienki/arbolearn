# usage: power.py [--check]
"""Estimate statistical power under a separate prior simulation."""

import argparse
import math
import random
import statistics

from allocation import FIXED, HERE, menu, placements, settle
from plan import require
from selection import prior

N = 16_384
K = 2_112
REPEATS = 1024
METHODS = (*FIXED, "random", "count", "zero")


def draw(rng):
    n = rng.choice((2, 8))
    p = [rng.random() for _ in range(32)]
    counts = tuple(sum(rng.random() < x for _ in range(2 * n)) for x in p)
    best = max(counts)
    z = rng.choice([i for i, x in enumerate(counts) if x == best])
    item = menu(n, counts, z)
    h = [sum(rng.random() < p[i] for _ in range(16)) for i in item.order[:8]]
    return item, h, p


def sample(rng, index):
    rows, paid, rates = zip(*(draw(rng) for _ in range(8)), strict=True)
    plans = placements(rows, index, 0)
    proposals = {name: settle(rows, plans[name], paid) for name in ("score", *METHODS)}
    ref = proposals["score"]
    count = proposals["count"]
    swaps = sum(a > b for a, b in zip(ref.widths, count.widths, strict=True))
    diff = {}
    for name in METHODS:
        delta = [
            9 * (r[x] - r[y])
            for r, x, y in zip(rates, ref.actions, proposals[name].actions, strict=True)
        ]
        diff[name] = delta
    return (
        swaps,
        int(ref.actions != count.actions),
        (*(math.fsum(diff[k]) / 8 for k in METHODS), int(min(diff["zero"]) < -0.5)),
    )


def clears(x):
    a, b = math.fsum(x[:K]) / K, math.fsum(x[K:]) / K
    if min(a, b) <= 0 or x[:K].count(x[0]) == K or x[K:].count(x[K]) == K:
        return False
    mu = (a + b) / 2
    var = math.fsum((v - mu) ** 2 for v in x) / (2 * K - 1)
    return mu > prior.Z * math.sqrt(var / (2 * K))


def report():
    rng = random.Random("precision-power-1")
    assigned, changed, rows = zip(*(sample(rng, i) for i in range(N)), strict=True)
    rng = random.Random("precision-draws-1")
    passed = []
    for _ in range(REPEATS):
        *gains, risk = zip(*(rng.choice(rows) for _ in range(2 * K)), strict=True)
        ok = [clears(x) for x in gains]
        ok.append(sum(risk) <= 177 and max(sum(risk[:K]), sum(risk[K:])) <= 105)
        passed.append([*ok, all(ok[:3]), all(ok)])
    power = list(map(statistics.fmean, zip(*passed, strict=True)))
    scale = (prior.Z + statistics.NormalDist().inv_cdf(0.8)) / math.sqrt(2 * K)
    out = []
    for i, x in enumerate(zip(*rows, strict=True)):
        label = METHODS[i] if i < len(METHODS) else "risk"
        sd = statistics.stdev(x)
        out.append(
            [
                label,
                statistics.fmean(x),
                sd,
                sd * scale if label != "risk" else "-",
                power[i],
            ]
        )
    return prior.render(
        "reference paired_mean sd detectable pass_rate", out
    ) + prior.render(
        "pools replicates different_placements mean_replaced different_actions fixed_joint first_five",
        [
            [
                N,
                REPEATS,
                sum(k > 0 for k in assigned),
                statistics.fmean(assigned),
                sum(changed),
                *power[-2:],
            ]
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = report()
    if args.check:
        require(result == (HERE / "power.txt").read_text(), "power mismatch")
    print(result, end="")
