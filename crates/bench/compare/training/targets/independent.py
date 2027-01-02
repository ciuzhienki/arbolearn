"""Recompute scored-slot timing decisions from cold and warm worker replies."""
# usage: python3 -BS independent.py RECORDS SEEDS [--transfer]

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def require(test, reason):
    if not test:
        raise ValueError(reason)


def inputs(folder, phase, transfer):
    data = (folder / (phase + ".seed")).read_bytes()
    plan = (HERE / ("transfer.md" if transfer else "plan.md")).read_text().splitlines()
    expected = [
        line
        for line in plan
        if len(line) == 64 and all(c in "0123456789abcdef" for c in line)
    ]
    i = ("validation", "a", "b").index(phase)
    require(
        len(expected) == 3
        and len(data) == 32
        and hashlib.sha256(data).hexdigest() == expected[i],
        "seed",
    )
    count = 4 if i == 0 else 12
    return [
        int(hashlib.sha256(data + j.to_bytes(4, "big")).hexdigest()[:8], 16)
        for j in range(count)
    ]


def key(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def summary(row):
    fit = row["fit"]
    timed = sorted(fit["times_ns"])
    require(len(timed) == 21 and timed[0] > 0, "clock")
    warm, tail = timed[10], timed[-2]
    ready = row["header"]["setup_ns"] + row["warmup"]["times_ns"][0]
    require(min(ready, row["total_ns"]) > 0, "negative time")
    return warm, tail, ready, row["total_ns"], row["memory"]["allocator"]["live_bytes"]


def values(row):
    head = row["header"]
    fit = row["fit"]
    config = [head[a] for a in ("problem", "weights", "build")]
    require(head["backend"] == "gpu" and head["build"]["cube_lt"], "wrong worker")
    for part in [row["warmup"], row["warm"], *row["extra"]]:
        for k in ("values", "losses"):
            require(key(part[k]) == key(fit[k]), "changed repeat")
    words = (
        len(fit["losses"])
        + sum(map(len, fit["values"]))
        + sum(map(len, row["model"].values()))
    )
    return words, key(
        [config, fit["losses"], fit["values"], row["model"], row["quality"]]
    )


def replay(root, seeds):
    setup = json.loads((root / "design.json").read_text())
    base, candidate = "base", "candidate"
    require(
        len(setup["affinity"]) == 2 and len(set(setup["workers"].values())) == 2,
        "metadata",
    )
    jobs = setup["jobs"]
    require(
        len(jobs) == 9 * len(seeds)
        and len(list(root.glob("*.json.gz"))) == 2 * len(jobs),
        "coverage",
    )
    stats = defaultdict(list)
    counts = Counter()
    costs = []
    history = defaultdict(list)
    for index, (group, case, spec, order) in enumerate(jobs):
        g, j = divmod(index, 9)
        expected = (
            ("double", 64, 64, 64),
            ("double", 128, 63, 95),
            ("dqn", 35, 17, 31),
        )[j // 3]
        task = ("lake", "cliff", "inventory")[j % 3]
        require(
            group == g and case == f"{g:02}-{j:02}" and spec["seed"] == seeds[g], "case"
        )
        require(
            [spec[t] for t in ("method", "steps", "batch", "hidden")] == list(expected)
            and spec["task"] == task,
            "shape",
        )
        require(
            [
                spec[t]
                for t in ("rate", "gamma", "sync", "engine", "boundary", "inference")
            ]
            == [0.004, 0.95, 8, "graph", "fit", "graph"],
            "training",
        )
        require(order == [base, candidate][:: (-1 if index % 2 else 1)], "order")
        rows = []
        for a in [base, candidate]:
            with gzip.open(root / f"{case}-{a}.json.gz", "rt") as stream:
                row = json.load(stream)
            require(row["header"]["problem"]["spec"] == spec, "trace")
            rows.append(row)
        result = values(rows[0])
        require(result == values(rows[1]), "outcome or input mismatch")
        counts["words"] += result[0]
        a, b = map(summary, rows)
        ratio = [Decimal(y) / x for x, y in zip(a, b, strict=True)]
        if j < 6:
            stats[g].append(ratio)
            history[spec["steps"], task].append(ratio[0])
            history[order[0]].append(ratio[0])
            for i, field in enumerate(("warm", "p95", "ready", "wall", "live")):
                if ratio[i] > Decimal("1.10" if i < 2 else "1.15"):
                    counts[field] += 1
            saved = a[0] - b[0]
            overhead = b[2] - a[2]
            if saved > 0:
                costs.append(max(1, 1 - ((-overhead) // saved)))
            elif overhead > 0:
                counts["never"] += 1
            if (
                ratio[0] > Decimal("1.10")
                or ratio[1] > Decimal("1.10")
                or ratio[2] > Decimal("1.15")
            ):
                print(
                    "inspect",
                    case,
                    expected[1],
                    task,
                    order[0],
                    *(round(float(z), 4) for z in ratio),
                )
    print("cost", dict(counts), "payback", len(costs), median(costs) if costs else None)
    for name, group in history.items():
        print("cell", name, float(median(group)), float(max(group)))
    limits = []
    for z, name in enumerate(("warm", "p95", "ready", "wall", "live")):
        # Sorting the products needs no floating-point logarithm.
        products = sorted(
            math.prod(point[z] for point in pts) for pts in stats.values()
        )
        values6 = [v ** (Decimal(1) / 6) for v in products]
        mid = median(values6)
        gate = mid if len(products) == 4 else values6[10]
        limits.append(gate)
        print(name, *[round(float(v), 9) for v in (mid, gate)])
    with (root / "device.csv").open() as f:
        samples = list(csv.reader(f))
    require(len(samples) > 0 and all(len(s) == 7 for s in samples), "sensor")
    print("sensors", len(samples), Counter(s[1].strip() for s in samples))
    print("passes", limits[0] < Decimal(".95") and limits[1] < Decimal("1.05"))
    return setup["workers"]


def audit(records, seeds, transfer):
    keys = set()
    previous = None
    with localcontext() as ctx:
        ctx.prec = 48
        for phase in ("validation", "a", "b"):
            numbers = inputs(seeds, phase, transfer)
            require(
                len(set(numbers)) == len(numbers) and keys.isdisjoint(numbers),
                "overlap",
            )
            keys.update(numbers)
            print("phase", phase)
            workers = replay(records / ("slots-" + phase), numbers)
            require(previous is None or previous == workers, "different programs")
            previous = workers


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path)
    cli.add_argument("seeds", type=Path)
    cli.add_argument("--transfer", action="store_true")
    opts = cli.parse_args()
    audit(opts.records, opts.seeds, opts.transfer)
