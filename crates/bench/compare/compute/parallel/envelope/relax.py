"""Bound all nonnegative interior penalties and prediction weights up to one."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from random import Random

import screen
from envelope import _positive, _prior, _sqrt, modes
from screen import BUDGET, COEFFICIENT, tasks


def branches(node):
    """Use the same children for the mean and maximum, in the acting player's units."""
    draws = _positive(node.credits) - 1
    tasks.require(sum(e.child.credits for e in node.edges) == draws, "credits")
    prior = _prior(e.weight for e in node.edges)
    boxes = []
    for edge in node.edges:
        lo, hi = values(edge.child)
        a, b = (F(edge.reward) + F(edge.scale) * x for x in (lo, hi))
        boxes.append((min(a, b), max(a, b)))
    return prior, boxes


def values(node):
    n, v = _positive(node.credits), F(node.value)
    if not node.edges:
        return v, v
    p, boxes = branches(node)
    low = sum(w * lo for w, (lo, _) in zip(p, boxes, strict=True))
    high = max(hi for _, hi in boxes)
    return min(low, ((n - 1) * low + v) / n), max(high, ((n - 1) * high + v) / n)


def retained(root):
    p, boxes = branches(root)
    scale = _sqrt(root.credits - 1)
    bounds = []
    for pair in boxes:
        products = [x * s / COEFFICIENT for x in pair for s in scale]
        bounds.append((min(products), max(products)))
    return modes(p, bounds)


def score(q, control, choices):
    best = max(q[i] for i in choices)
    gap = best - q[control]
    return Counter(
        n=1,
        flat=max(q) - q[control],
        floor=max(q) - best,
        missed=int(best != max(q)),
        fixed=int(len(choices) == 1),
        severe=int(gap <= -26),
        wins=int(gap >= 26),
    )


def panel():
    salt = screen.checked_salt()
    totals = defaultdict(Counter)
    for i in range(48):
        for task in tasks.TASKS:
            world, seed = tasks.instance(salt, task, i)
            graphs = [tasks.graph(world, f) for f in (0, 1)]
            q = tasks.solve(graphs[0])[0]
            for p, v, f in tasks.CASES:
                table = tasks.Table(graphs[f], p, v)
                action, _ = screen.flat(table, BUDGET, Random(seed))
                tasks.require((table.calls, table.steps) == (71, 70), "Flat costs")
                choices = retained(screen.build(table, seed, BUDGET))
                row = score(q, action, choices)
                for group in (task, "all", f"prior{p}", f"leaf{v}", f"model{f}"):
                    totals[group].update(row)
    for task in tasks.TASKS:
        tasks.require(totals[task]["n"] == 384, "decision count")
        tasks.require(
            totals[task]["flat"] == screen.history(task, "Flat"), "Flat regret mismatch"
        )
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", required=True)
    parser.parse_args()
    totals = panel()
    all_rows = totals["all"]
    print("group", *all_rows, sep="\t")
    for group, row in totals.items():
        print(group, *(row[k] for k in all_rows), sep="\t")
    print("Strictly beating Flat excluded", all_rows["floor"] >= all_rows["flat"])
    print("Mean gain of 0.005 excluded", screen.excluded(all_rows))


if __name__ == "__main__":
    main()
