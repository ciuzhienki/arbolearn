"""Recalculate the holdout medians from integer timing products and compare outputs."""

import argparse
import csv
from collections import Counter
from fractions import Fraction
from itertools import groupby
from math import comb
from pathlib import Path

from jobs import COUNTS, SHAPES, TASKS, require


def load(file):
    times = {}
    outputs = {}
    with file.open() as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        for key, group in groupby(rows, key=lambda r: (r["case"], r["task"])):
            sample = list(group)
            require(key not in times and len(sample) == 4, f"bad block {key}")
            require(
                "".join(r["arm"] for r in sample) in ("0110", "1001"),
                f"unbalanced pair {key}",
            )
            words = {(r["words"], r["hash"]) for r in sample}
            require(len(words) == 1, f"disagreement {key}")
            outputs[key] = words.pop()
            costs = [sum(int(r["ns"]) for r in sample if r["arm"] == s) for s in "01"]
            times[key] = Fraction(costs[1], costs[0])
    return outputs, times


def limits(values, width):
    ordered = sorted(values)
    n = len(ordered)
    require(n == 48, "holdout size changed")
    # A binomial interval found from the central probability, using exact integers.
    left = max(
        i
        for i in range(n // 2)
        if sum(comb(n, j) for j in range(i + 1, n - i)) * 240 >= 239 * (2**n)
    )
    rows = [
        float(ordered[i]) ** (1 / width)
        for i in (left, n // 2 - 1, n // 2, n - left - 1)
    ]
    return rows[0], (rows[1] + rows[2]) / 2, rows[-1]


def audit(root, phase):
    reference = None
    for backend in ("cpu", "arm", "gpu"):
        control = None
        for pair in ("aa", "ab"):
            words, times = load(root / backend / f"{phase}-{pair}.tsv")
            if control is None:
                control = words
            require(words == control, "different output across binaries")
            require(len(times) == COUNTS[phase] * len(SHAPES) * len(TASKS), "row count")
            for tasks in (TASKS[:-1], TASKS):
                products = []
                for block in range(COUNTS[phase]):
                    product = Fraction(1)
                    for name in SHAPES:
                        case = f"{phase}-{block:02d}-{name}"
                        for task in tasks:
                            product *= times[case, task]
                    products.append(product)
                summary = limits(products, len(SHAPES) * len(tasks))
                print(phase, backend, pair, len(tasks), *(f"{x:.8f}" for x in summary))
        if reference is None:
            reference = control
        require(reference.keys() == control.keys(), "different cases")
        changes = Counter(
            task
            for (case, task), word in control.items()
            if word != reference[case, task]
        )
        print(phase, backend, "different checksums from x86", dict(changes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for panel in ("a", "b"):
        audit(args.root, panel)
