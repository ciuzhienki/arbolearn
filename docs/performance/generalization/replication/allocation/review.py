"""Recover both players' expected utilities from integer visit counts."""

import csv
import itertools
import lzma
import math
import statistics
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
PANELS = (2677001, 2787001)
BUDGETS = ((32, 32, 32), (64, 16, 16), (16, 40, 40), (32, 48, 16))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def evaluate(g, reports, majority):
    # Each probability is for action True in the original physical order.
    prior = F(4 if majority else 1, 5)
    no, yes = reports
    marginal = (1 - prior) * no + prior * yes
    public = g * marginal + (1 - g) * (1 - marginal)
    private = ((1 - prior) * (1 - no) * (2 - g) + prior * yes * (1 + g)) / 2
    honest = (1 - prior) * (1 - g) + prior * g
    best = max(marginal, 1 - marginal)
    revealed = (1 - prior) * max(no, 1 - no) + prior * max(yes, 1 - yes)
    require(
        public <= best <= revealed <= 1 and private <= (1 + honest) / 2,
        "information bounds",
    )
    return public, private, honest, revealed - best, best - public


def read(rows, seed, majority, budget, belief):
    label, *raw = next(rows)
    values = list(map(int, raw[:-2]))
    guess, common, rare = budget
    false, true = (rare, common) if majority else (common, rare)
    require(
        label == "signal"
        and values[:6] == [seed, majority, guess, false, true, belief],
        "wrong fit",
    )
    require(guess + false + true == 96, "wrong cost")
    g, no, yes = (
        F(n, b) for n, b in zip(values[6:], (guess, false, true), strict=True)
    )
    require(all(0 <= p <= 1 for p in (g, no, yes)), "action count")
    score = evaluate(g, (no, yes), majority)
    require(
        all(
            abs(v - float(x)) < 1e-12 for v, x in zip(score[:2], raw[-2:], strict=True)
        ),
        "payoff",
    )
    return g, (no, yes), score


def orientation(rows, seed, majority):
    results = {}
    for budget in BUDGETS:
        g, r, score = read(rows, seed, majority, budget, 8)
        _, other, blind = read(rows, seed, majority, budget, 5)
        require(r == other, "private policy depends on public belief")
        if budget == BUDGETS[0]:
            g0, r0, base = g, r, score[0]
        if budget[0] == 32:
            require(g == g0, "private allocation changed the same public search")
        ab = evaluate(g0, r, majority)[0]
        ba = evaluate(g, r0, majority)[0]
        actor = ((ba - base) + (score[0] - ab)) / 2
        opponent = ((ab - base) + (score[0] - ba)) / 2
        require(actor + opponent == score[0] - base, "decomposition")
        results[budget] = (*score, score[0] - blind[0], actor, opponent)
    return results


def collect():
    groups = defaultdict(list)
    with lzma.open(HERE / "counts.csv.xz", "rt") as f:
        rows = csv.reader(f)
        for panel in PANELS:
            for seed in range(panel, panel + 256):
                a, b = (orientation(rows, seed, majority) for majority in (0, 1))
                for budget in BUDGETS:
                    groups[panel, budget].append(
                        tuple(
                            (x + y) / 2
                            for x, y in zip(a[budget], b[budget], strict=True)
                        )
                    )
        require(next(rows, None) is None, "surplus fit")
    return groups


def render():
    groups = collect()
    labels = (
        "public",
        "private",
        "honest",
        "information",
        "shortfall",
        "prior",
        "actor",
        "opponent",
    )
    lines = ["panel\tvisits\tmetric\tmean\tdelta\tse\twins\tties\tlosses"]
    for panel, budget in itertools.product(PANELS, BUDGETS):
        baseline = groups[panel, BUDGETS[0]]
        sample = groups[panel, budget]
        allocation = "/".join(map(str, budget))
        for i, label in enumerate(labels):
            values = [r[i] for r in sample]
            # Prior, actor and opponent are already paired differences.
            d = (
                values
                if i >= 5
                else [v - b[i] for v, b in zip(values, baseline, strict=True)]
            )
            more = sum(v > 0 for v in d)
            less = sum(v < 0 for v in d)
            mean = statistics.fmean(values)
            delta = statistics.fmean(d)
            se = float(statistics.stdev(d)) / math.sqrt(len(d))
            lines.append(
                f"{panel}\t{allocation}\t{label}\t{mean:.6f}\t{delta:+.6f}\t{se:.6f}\t{more}\t{d.count(0)}\t{less}"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
