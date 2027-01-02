"""Check the fixed 70-transition Arena panel without stored decisions."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from random import Random
from runpy import run_path
from types import SimpleNamespace

from envelope import _GRID, Edge, Node, modes, score_bounds

BASE = Path(__file__).resolve().parents[1]
ARENA = BASE / "arena"
ORACLE = SimpleNamespace(**run_path(str(BASE / "segments/oracle.py")))
sys.path.insert(0, str(ARENA))
try:
    import tasks
    from methods import flat
finally:
    sys.path.pop(0)

BUDGET = 70
COEFFICIENT = F(1, 4)


def build(table, seed, budget):
    """Use the segment oracle's point counts and the worker's credit addresses."""
    table.reset()

    def visit(s, n):
        slot = table.calls
        _, value = table.predict(s)
        if n == 1:
            return Node(n, value)
        weights = table.weights[s]
        counts = ORACLE.allocate(weights, n - 1, ORACLE.odd(seed, slot))
        edges = []
        for a, size in enumerate(counts):
            if size:
                reward, scale, child = table.step(s, a, None)
                tasks.require(scale == 1, "need unit positive continuation")
                edges.append(Edge(weights[a], visit(child, size), reward))
        tasks.require(table.calls == slot + n, "subtree address")
        return Node(n, value, tuple(edges))

    root = visit(0, budget + 1)
    tasks.require(len(root.edges) == len(table.weights[0]), "missing root action")
    tasks.require((table.calls, table.steps) == (budget + 1, budget), "tree costs")
    return root


def candidates(table, seed, budget):
    """Return outer sets for the original and relaxed policies in ideal arithmetic."""
    root = build(table, seed, budget)
    weights = tuple(edge.weight for edge in root.edges)
    boxes = score_bounds(root, COEFFICIENT)
    # All scales are +1. Before outward rounding, each minimum is the original score.
    narrow = [(lo, min(hi, lo + (2 * budget**2 + abs(lo)) / _GRID)) for lo, hi in boxes]
    original, relaxed = modes(weights, narrow), modes(weights, boxes)
    tasks.require(original and set(original) <= set(relaxed), "empty or inverted set")
    return original, relaxed


def score(q, control, original, relaxed):
    """Only this step can consult exact action labels."""
    top = max(q)
    low = top - max(q[i] for i in original)
    high = top - min(q[i] for i in original)
    optimistic = top - max(q[i] for i in relaxed)
    gap = top - q[control] - optimistic
    return Counter(
        n=1,
        flat=top - q[control],
        original_low=low,
        original_high=high,
        ambiguous=int(len(original) > 1),
        fixed=int(len(relaxed) == 1),
        floor=optimistic,
        missed=int(optimistic > 0),
        severe=int(gap <= -26),
        wins=int(gap >= 26),
    )


def excluded(row):
    """Test only the necessary 0.005 mean improvement, with equality allowed."""
    return 200 * (row["flat"] - row["floor"]) < tasks.SCALE * row["n"]


def checked_salt():
    commitments = json.loads((ARENA / "commitments.json").read_bytes())
    revealed = json.loads((ARENA / "reveals.json").read_bytes())
    salt = bytes.fromhex(revealed["validation"])
    tasks.require(
        len(salt) == 16 and sha256(salt).hexdigest() == commitments["validation"],
        "validation commitment",
    )
    return salt


def panel(salt):
    totals = defaultdict(Counter)
    for i in range(48):
        for task in tasks.TASKS:
            world, seed = tasks.instance(salt, task, i)
            graphs = [tasks.graph(world, f) for f in (0, 1)]
            q = tasks.solve(graphs[0])[0]
            for p, v, f in tasks.CASES:
                table = tasks.Table(graphs[f], p, v)
                control, _ = flat(table, BUDGET, Random(seed))
                tasks.require((table.calls, table.steps) == (71, 70), "Flat costs")
                row = score(q, control, *candidates(table, seed, BUDGET))
                for group in (task, "all", f"prior{p}", f"leaf{v}", f"model{f}"):
                    totals[group].update(row)
    tasks.require(totals["all"]["n"] == 768, "panel size")
    return totals


def history(task, method):
    with (ARENA / "quality.tsv").open(encoding="utf-8", newline="") as f:
        (row,) = (
            r
            for r in csv.DictReader(f, delimiter="\t")
            if (r["stage"], r["task"], r["budget"], r["method"])
            == ("validation", task, "70", method)
        )
    # Round-trip the ten decimal places in the old table to an integer tick total.
    denominator = 384 * 512
    ticks = round(F(row["regret"]) * denominator)
    tasks.require(
        int(row["n"]) == 384 and f"{ticks / denominator:.10f}" == row["regret"],
        "summary precision",
    )
    return ticks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", required=True, action="store_true")
    parser.parse_args()
    totals = panel(checked_salt())
    keys = tuple(totals["all"])
    print("group", *keys, sep="\t")
    for group, row in totals.items():
        print(group, *(row[k] for k in keys), sep="\t")
    for task in tasks.TASKS:
        row = totals[task]
        flat_ticks, old = history(task, "Flat"), history(task, "K0.25")
        tasks.require(row["flat"] == flat_ticks, "Flat regret mismatch")
        residual = old - min(max(old, row["original_low"]), row["original_high"])
        print(task, "Flat", flat_ticks, "K0.25", old, "outside interval by", residual)
    print(
        "Ideal mean threshold",
        "excluded" if excluded(totals["all"]) else "not excluded",
    )


if __name__ == "__main__":
    main()
