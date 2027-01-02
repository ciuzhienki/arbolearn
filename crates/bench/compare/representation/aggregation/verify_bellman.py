"""Join action-level losses to the original return comparisons by training block."""

import csv
import sys
from itertools import product
from math import isfinite
from pathlib import Path

from verify import BLOCKS, TASKS, VIEWS, require
from verify_prediction import MAPS, POLICIES, estimate
from verify_prediction import read as returns

ARCHIVE = Path(__file__).with_name("bellman.csv")
COUNTS = ("rows", "common", "missing_raw", "missing_prediction")
PROBES = ("motion", "reward", "constant", "coordinates")


def read(scores):
    data = {}
    with ARCHIVE.open(newline="") as stream:
        for fields in csv.DictReader(stream):
            key = (
                fields.pop("task"),
                fields.pop("view"),
                int(fields.pop("block")),
                int(fields.pop("action")),
            )
            require(key not in data, key)
            data[key] = {
                k: int(v) if k in COUNTS else float(v) for k, v in fields.items()
            }
    counts = {}
    groups = {}
    for task, view, b in product(TASKS, VIEWS, BLOCKS):
        key = task, view, b
        rows = [data.pop((*key, a)) for a in range(TASKS[task])]
        require(sum(r["rows"] for r in rows) == 1024, key)
        for a, r in enumerate(rows):
            n, common, x, y = (r[k] for k in COUNTS)
            require(counts.setdefault((task, b, a), n) == n, "different diagnostics")
            require(all(isfinite(t) and t >= 0 for t in r.values()), "loss")
            require(max(x, y) <= n - common <= x + y, "support")
            for name in MAPS:
                if scores[task, view, b, name]["minimum"]:
                    require(not r["missing_" + name], "covered pair")
                require(r[name + "_discount"] <= 0.97**2 * common + 1e-10, "discount")
                zero = "reward" if task == "cart" else "discount"
                require(r[name + "_" + zero] == 0, "constant target")
                if not common:
                    require(
                        not any(v for k, v in r.items() if k.startswith(name)), "empty"
                    )
        groups[key] = rows
    require(not data, "extra actions")
    return groups


def changes(rows):
    n = sum(r["common"] for r in rows)
    if not n:
        return None

    def difference(k):
        total = [sum(r[m + "_" + k] for r in rows) for m in MAPS]
        return (total[1] - total[0]) / n

    reward = difference("reward")
    return {
        "motion": difference("motion"),
        "reward": reward,
        "constant": reward + difference("discount"),
        "coordinates": reward + difference("coordinate"),
    }


def signs(values):
    return sum(x < 0 for x in values), sum(x > 0 for x in values)


def ranking(pairs):
    losses = [d for d, g in pairs if g < 0]
    gains = [d for d, g in pairs if g > 0]
    if not losses or not gains:
        return None
    hits = sum((a > b) + 0.5 * (a == b) for a in losses for b in gains)
    return hits / (len(losses) * len(gains))


def report(groups, scores):
    for t, v in product(TASKS, VIEWS):
        blocks = {b: changes(groups[t, v, b]) for b in BLOCKS}
        used = [b for b in BLOCKS if blocks[b] is not None]
        n = sum(r["common"] for b in BLOCKS for r in groups[t, v, b])
        print(t, v, "common", n, "blocks", len(used))
        errors = {probe: [blocks[b][probe] for b in used] for probe in PROBES}
        if n == 1024 * len(BLOCKS):
            heads = [scores[t, v, b, "prediction"] for b in used]
            errors["linear"] = [r["test_linear"] - r["test_mean"] for r in heads]
        for probe, diffs in errors.items():
            print(
                probe,
                estimate(diffs) if len(diffs) > 1 else diffs,
                "ties",
                diffs.count(0),
            )
        for p in POLICIES:
            gains = [
                scores[t, v, b, "prediction"][p] - scores[t, v, b, "raw"][p]
                for b in used
            ]

            print(p, "losses and gains", signs(gains), "ties", gains.count(0))
            for probe, diffs in errors.items():
                pairs = list(zip(diffs, gains))
                flagged = [x for d, x in pairs if d > 0]
                reduced = [
                    ranking(pairs[:i] + pairs[i + 1 :]) for i in range(len(pairs))
                ]
                valid = [x for x in reduced if x is not None]
                print(
                    probe,
                    "higher error",
                    signs(flagged),
                    "AUC",
                    ranking(pairs),
                    "omit one",
                    (min(valid), max(valid)) if valid else None,
                )


if __name__ == "__main__":
    scores = returns()
    report(read(scores), scores)
    if len(sys.argv) == 2:
        require(
            Path(sys.argv[1]).read_bytes() == ARCHIVE.read_bytes(), "replay differs"
        )
