# usage: fit.py --input FILE [--seeds FILE]
"""Fit the signed change in return at each level using development roots only."""

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plan import BUDGETS, require
from readings import controls, read
from run import HERE, read_seeds

LEVELS = (0, 1, 2, 4)


def sequential(values):
    total = 0.0
    for x in values:
        total += x
    return total


def features(root):
    averages = [(a + b) / 2 for a, b in zip(root.q, root.r)]
    center = sequential(averages) / root.n
    sd = math.sqrt(sequential((x - center) ** 2 for x in averages) / root.n)
    weights = [math.exp((x - center) / sd if sd else 0) for x in averages]
    total = sequential(weights)
    entropy = -sequential(x / total * math.log(x / total) for x in weights)
    best, second = sorted(averages, reverse=True)[:2]
    return (
        best,
        best - second,
        best - min(averages),
        entropy,
        max(abs(a - b) for a, b in zip(root.q, root.r)),
        (max(root.q) + max(root.r)) / 2 - best,
    )


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def solve(matrix, rhs):
    """Solve the regularized normal equations with partial pivoting."""

    work = [[*row, y] for row, y in zip(matrix, rhs, strict=True)]
    for i in range(len(rhs)):
        best = max(range(i, len(rhs)), key=lambda j: abs(work[j][i]))
        work[i], work[best] = work[best], work[i]
        pivot = work[i][i]
        require(abs(pivot) > 1e-10, "singular system")
        work[i] = [x / pivot for x in work[i]]
        for j, row in enumerate(work):
            if i != j:
                work[j] = [x - row[i] * y for x, y in zip(row, work[i], strict=True)]
    slopes = [row[-1] for row in work]
    require(
        max(abs(dot(row, slopes) - y) for row, y in zip(matrix, rhs, strict=True))
        < 1e-8,
        "normal equation residual",
    )
    return slopes


def ridge(inputs, labels):
    columns = list(zip(*inputs))
    n = len(inputs)
    means = [math.fsum(col) / n for col in columns]
    centered = [[x - m for x in col] for col, m in zip(columns, means, strict=True)]
    scales = [math.sqrt(dot(col, col) / n) or 1.0 for col in centered]
    z = [[v / s for v in col] for col, s in zip(centered, scales, strict=True)]
    gram = [[dot(a, b) + (i == j) for i, a in enumerate(z)] for j, b in enumerate(z)]
    output = []
    for target in zip(*labels):
        mean = math.fsum(target) / n
        y = [v - mean for v in target]
        slopes = solve(gram, [dot(col, y) for col in z])
        raw = [w / s for w, s in zip(slopes, scales, strict=True)]
        output.extend([mean - dot(means, raw), *raw])
    return output


def responses(pool, budget, i, anchor):
    y = pool.inputs[i].truth
    base = y[pool.arms["zero"][i].action]
    return tuple(
        y[pool.arms[level * budget // 2, anchor][i].action] - base
        for level in LEVELS[1:]
    )


def fit(pools):
    inputs, labels = defaultdict(list), defaultdict(list)
    for pool in pools:
        for i, root in enumerate(pool.inputs):
            inputs[pool.task].append(features(root))
            for budget in BUDGETS:
                key = pool.task, budget
                anchor, _ = controls()[key]
                labels[key].append(responses(pool, budget, i, anchor))
    require(set(labels) == set(controls()), "incomplete development tasks")
    text = ["task\tB\t" + "\t".join(f"w{i}" for i in range(21))]
    for key, target in sorted(labels.items()):
        task, budget = key
        require(len(target) == len(inputs[task]) == 512, "incomplete training roots")
        weights = ridge(inputs[task], target)
        text.append(
            f"{task}\t{budget}\t" + "\t".join(format(w, ".12g") for w in weights)
        )
    return "\n".join(text) + "\n"


def parse(text):
    fits = {}
    for line in text.splitlines()[1:]:
        task, budget, *values = line.split("\t")
        require(len(values) == 21, "coefficient count")
        fits[task, int(budget)] = tuple(map(float, values))
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.json")
    options = parser.parse_args()
    sys.stdout.write(fit(read(options.input, read_seeds(options.seeds), "dev")))
