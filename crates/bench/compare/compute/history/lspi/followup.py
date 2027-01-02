"""Exploratory checks after the screen. These do not enter the spending rule."""

import json
import lzma
import math
import statistics
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path

from summarize import KEY, SEVERE, TOL, N, rows, write

PLANNERS = ("Local", "Quadratic", "Pooled")


def solve(aug):
    # Fraction-free elimination followed by rational back substitution.
    previous = 1
    for j in range(18):
        p = next(i for i in range(j, 18) if aug[i][j])
        aug[j], aug[p] = aug[p], aug[j]
        pivot = aug[j][j]
        for i in range(j + 1, 18):
            for k in range(j + 1, 19):
                value, rem = divmod(pivot * aug[i][k] - aug[i][j] * aug[j][k], previous)
                if rem:
                    raise ArithmeticError("inexact elimination")
                aug[i][k] = value
        previous = pivot
    x = [F(0)] * 18
    for i in reversed(range(18)):
        x[i] = (
            aug[i][-1] - sum((aug[i][k] * x[k] for k in range(i + 1, 18)), F(0))
        ) / aug[i][i]
    return x


def exact_cycle(label, worker):
    # z is four times the feature and the full augmented system is scaled by 1600.
    z = []
    for i in range(30):
        x = label["anchors"][i // 6] - 4
        s = 2 * (i % 2) - 1
        t = i % 6 // 2 - 1
        z.append((4, x, 4 * s, 4 * t, x * s, x * t))
    policies = [[0] * 30]
    margins = []
    for expected in worker["fits"]["LSPI"]["moves"]:
        aug = [[1600 * int(i == j) for j in range(19)] for i in range(18)]
        for i, actions in enumerate(worker["counts"]):
            for a, (count, cents, good) in enumerate(actions):
                if not count:
                    continue
                future = []
                if i % 6 < 4:
                    j = (i // 2 + 1) * 2
                    future = [(j, count - good), (j + 1, good)]
                for u, x in enumerate(z[i], start=6 * a):
                    aug[u][-1] += 4 * x * cents
                    for v, y in enumerate(z[i], start=6 * a):
                        aug[u][v] += 100 * count * x * y
                    for j, n in future:
                        for v, y in enumerate(z[j], start=6 * policies[-1][j]):
                            aug[u][v] -= 95 * n * x * y
        w = solve(aug)
        q = [
            [sum(x * w[u] for u, x in enumerate(v, start=6 * a)) / 4 for a in range(3)]
            for v in z
        ]
        policy = [
            next(i for i, y in enumerate(row) if max(row) - y <= F(1, 10**10))
            for row in q
        ]
        if policy != expected or policies[-1] == policy:
            raise ValueError("exact policy mismatch")
        policies.append(policy)
        margins.append(min(max(row) - sorted(row)[1] for row in q))
    repeat = policies[:-1].index(policies[-1])
    return (
        label["task"],
        label["history"],
        label["visible"],
        label["stop"],
        label["sweeps"],
        len(margins),
        repeat,
        len(margins) - repeat,
        float(min(margins[repeat:])),
    )


def explore(key, panel):
    if len(panel) != N:
        raise ValueError("wrong number of pairs")

    def mean(method):
        return statistics.fmean(r["scores"][method]["return"] for r in panel)

    top = max(map(mean, PLANNERS))
    fixed = next(m for m in PLANNERS if top - mean(m) <= TOL)
    delta = [r["scores"]["FQI"]["return"] - r["scores"][fixed]["return"] for r in panel]
    return (
        *key,
        fixed,
        statistics.fmean(delta),
        statistics.stdev(delta) / math.sqrt(N),
        sum(x > TOL for x in delta),
        sum(abs(x) <= TOL for x in delta),
        sum(x < -TOL for x in delta),
        min(delta),
        sum(x <= SEVERE for x in delta),
    )


def main(directory, target):
    with (
        lzma.open(directory / "worker.jsonl.xz", "rt") as raw,
        lzma.open(directory / "scores.jsonl.xz", "rt") as scores,
    ):
        reports = list(map(json.loads, scores))
        witnesses = [
            exact_cycle(label, worker)
            for label, worker in zip(reports, map(json.loads, raw), strict=True)
            if worker["fits"]["LSPI"]["status"] == "cycle"
        ]
    comparisons = []
    for key in product(("recovery", "throughput"), (1, 2), ("early", "late")):
        comparisons.append(
            explore(key, [s for s in reports if tuple(s[k] for k in KEY) == key])
        )
    write(
        target / "cycles.tsv",
        rows(
            (
                "task",
                "history",
                "visible",
                "stop",
                "sweeps",
                "solves",
                "first_seen",
                "period",
                "min_cycle_gap",
            ),
            witnesses,
        ),
    )
    write(
        target / "exploratory.tsv",
        rows(
            (
                *KEY,
                "fixed_planner",
                "fqi_diff",
                "paired_se",
                "wins",
                "ties",
                "losses",
                "worst",
                "severe",
            ),
            comparisons,
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
