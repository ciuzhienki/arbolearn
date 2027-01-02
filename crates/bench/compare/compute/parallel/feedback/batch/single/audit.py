"""Replay exact mark laws and the earlier fixed grid."""
# usage: python3 -BS audit.py [--smoke]

import argparse
import sys
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
from statistics import median

from absorb import outcomes, raw
from estimate import Conditional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import one
import set_label
from one_check import check, grid, l2, normalized, ratio


def work(p, s, m, x):
    labels = range(len(p))
    u = normalized(p, m)
    pi = normalized(p, x)
    mu = tuple(a - b for a, b in zip(u, pi, strict=True))
    prior = outcomes(p, s, m, x, marked=False)
    marked = outcomes(p, s, m, x, marked=True)
    check(sum(prior.values()) == sum(marked.values()) == 1, "law total")
    totals = defaultdict(F)
    for (_, i, j), weight in marked.items():
        totals[i, j] += weight
    check(
        all(totals[i, j] == u[i] * pi[j] for i in labels for j in labels), "endpoints"
    )
    masses = defaultdict(F)
    by_set = defaultdict(lambda: [F(0)] * len(p))
    risk = F(0)
    pairs = 0
    for (order, _, _), prob in prior.items():
        record = Conditional(*[tuple(z[i] for i in order) for z in (p, m, x)], s)
        check(record.probability == prob > 0, "record probability")
        for a, row in record.rows():
            for b, value in enumerate(row):
                check(
                    prob * value == marked.get((order, order[a], order[b]), 0),
                    "conditional mass",
                )
                pairs += 1
        g = record.gradient()
        key = tuple(sorted(order))
        dense = [F(0)] * len(p)
        for i, c in zip(order, g, strict=True):
            by_set[key][i] += prob * c
            dense[i] = c
        check(sum(g) == 0, "residual")
        masses[key] += prob
        risk += prob * l2(dense, mu)

    pooled = original = F(0)
    total = [F(0)] * len(p)
    for key, mass in masses.items():
        record = Conditional(*[tuple(z[i] for i in key) for z in (p, m, x)], s)
        probability, values = record.unordered()
        check(probability == mass, "set mass")
        dense = [F(0)] * len(p)
        for i, value in zip(key, values, strict=True):
            dense[i] = value
            check(value * mass == by_set[key][i], "set gradient")
            total[i] += value * mass
        pooled += mass * l2(dense, mu)
        observed = {i: x[i] for i in key}
        oldprob, before = set_label.label(p, s, m, observed)
        check(oldprob == mass, "known student set mass")
        original += mass * l2(before, pi)
        if len(p) == 2:
            expected = one.binary(p, s, m, observed)
            check(tuple(u[i] - dense[i] for i in labels) == expected, "binary optimum")
    check(tuple(total) == mu, "gradient")
    second, norm = raw(p, s, m, x, u, pi)
    upper = (2 + 1 / (1 - s)) * norm
    check(second <= upper, "weighted bound")
    raw_risk = second - sum(a * a for a in mu)
    check(0 <= pooled <= risk <= raw_risk, "conditioning")
    if pi == u:
        check(raw_risk == pooled == risk == original == 0, "zero at agreement")
    rel = ratio(F(1), pi, u) * float((1 - s * s) / 4) if pi != u else 0.0
    return len(prior), pairs, raw_risk, risk, pooled, original, rel


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    smoke = cli.parse_args().smoke
    answers = []
    for i, case in enumerate(grid()):
        if smoke and i % 101:
            continue
        answers.append(work(*case))
        if len(answers) % 500 == 0:
            print("checked", len(answers), flush=True)
    print(
        "cases",
        len(answers),
        "orders",
        sum(r[0] for r in answers),
        "pairs",
        sum(r[1] for r in answers),
    )
    for j, title in enumerate(("raw", "order", "set", "dense_student"), 2):
        values = [(float(row[j]) * row[6], i) for i, row in enumerate(answers)]
        print(
            title,
            "versus lower constant",
            max(values),
            "above",
            sum(x > 1 for x, _ in values),
        )
    for a, b in ((3, 2), (4, 3), (4, 5), (3, 5)):
        vals = [row[a] / row[b] for row in answers if row[b]]
        print(
            a,
            b,
            len(vals),
            sum(v < 1 for v in vals),
            sum(v > 1 for v in vals),
            *map(float, (min(vals), median(vals), max(vals))),
        )
    if not smoke:
        check(len(answers) == 8100, "incomplete grid")


if __name__ == "__main__":
    main()
