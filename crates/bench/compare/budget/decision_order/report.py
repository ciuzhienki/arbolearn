"""Check paired decision_order records from stdin and report position-level uncertainty."""

import csv
import json
import math
import sys
from itertools import product
from statistics import fmean, stdev

POSITIONS = 512
REPEATS = 4
BUDGETS = (32, 128)
ARMS = ("stable", "shuffled")


def require(condition, context):
    if not condition:
        raise ValueError(context)


def read(source, count=POSITIONS):
    rows, boards, seeds = {}, set(), set()
    last = -1
    expected = product(range(count), range(REPEATS), BUDGETS)
    for key, row in zip(expected, map(json.loads, source), strict=True):
        i, repeat, budget = key
        require((row["id"], row["repeat"], row["budget"]) == key, key)
        if repeat == 0 and budget == 32:
            require(row["key"] not in boards and row["line"] > last, key)
            boards.add(row["key"])
            last = row["line"]
        else:
            first = rows[i, 0, 32]
            require(all(row[k] == first[k] for k in ("line", "key", "values")), key)
        seed = (row["search"], row["leaf"])
        if budget == 32:
            require(seed not in seeds, key)
            seeds.add(seed)
        else:
            short = rows[i, repeat, 32]
            require(seed == (short["search"], short["leaf"]), key)
        values = dict(row["values"])
        require(2 <= len(values) == len(row["values"]) <= 10, key)
        require(
            len(set(values.values())) >= 2 and set(values.values()) <= {-1, 0, 1}, key
        )
        for arm in ARMS:
            result = row[arm]
            require("error" not in result, (key, arm, result))
            order = result["order"]
            require(sorted(order) == sorted(values), key)
            if arm == "stable":
                require(order == sorted(values), key)
            if budget == 128:
                require(order == rows[i, repeat, 32][arm]["order"], key)
            exact = values[result["action"]]
            regret = max(values.values()) - exact
            require(
                (result["exact"], result["regret"], result["hit"])
                == (exact, regret, regret == 0),
                key,
            )
            require(
                0 < result["evaluations"] <= result["nodes"] and result["plies"] > 0,
                key,
            )
            require(0 < result["visits"] <= budget, key)
            require(
                regret == 0 if result["solved"] else result["visits"] == budget, key
            )
        rows[key] = row
    return rows


def changes(values):
    return [
        sum(v < 0 for v in values),
        sum(v == 0 for v in values),
        sum(v > 0 for v in values),
    ]


def compare(left, right):
    diff = [b - a for a, b in zip(left, right, strict=True)]
    groups = [fmean(diff[i : i + REPEATS]) for i in range(0, len(diff), REPEATS)]
    return [
        fmean(left),
        fmean(right),
        fmean(groups),
        stdev(groups) / math.sqrt(len(groups)),
        *changes(diff),
        *changes(groups),
    ]


def report(rows, output):
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "comparison",
            "metric",
            "left",
            "right",
            "delta",
            "paired_se",
            "lower",
            "same",
            "higher",
            "positions_lower",
            "positions_same",
            "positions_higher",
        ]
    )
    for budget in BUDGETS:
        panel = [row for row in rows.values() if row["budget"] == budget]
        for field in (
            "regret",
            "hit",
            "visits",
            "evaluations",
            "plies",
            "nodes",
            "solved",
        ):
            left, right = ([r[arm][field] for r in panel] for arm in ARMS)
            writer.writerow([budget, field, *compare(left, right)])
    for arm in ARMS:
        left, right = (
            [r[arm]["regret"] for r in rows.values() if r["budget"] == budget]
            for budget in BUDGETS
        )
        writer.writerow([arm, "regret", *compare(left, right)])


if __name__ == "__main__":
    report(read(sys.stdin), sys.stdout)
