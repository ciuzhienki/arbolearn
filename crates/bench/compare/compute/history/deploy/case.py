"""Explain the largest inventory loss to Final by switching one action at a time."""

import csv
import io
import json
import lzma
from itertools import islice

import panels
from calibration import HERE, cohort, evidence, require, table
from laws import LAWS, returns
from paired import recipes


def diagnostic(folder, summary):
    rows = csv.DictReader(io.StringIO(summary), delimiter="\t")
    case = min(
        (
            row
            for row in rows
            if row["task"] == "inventory" and row["control"] == "Final"
        ),
        key=lambda row: float(row["worst"]),
    )
    panel, index = case["panel"], int(case["offset"]) - 1
    end = int(case["horizon"])
    pair = panels.seeds(HERE / "seeds.tsv")[panel][index]
    with lzma.open(folder / f"{panel}.jsonl.xz") as f:
        row = json.loads(next(islice(f, index, index + 1)))[1]
    row.pop("meters")
    cohort.identity(row, "inventory", *pair)
    fits = list(evidence.inspect("inventory", row, panels.ANCHORS[1]))
    fit = next(fit for fit in fits if fit.end == end)
    chosen = recipes()["inventory", end]
    names = [chosen[key].split("/")[0] for key in (case["arm"], "Final")]
    left, right = (fit.policy(name, 1) for name in names)

    def score(policy):
        return {law: returns("inventory", law, policy)[0] for law in LAWS["inventory"]}

    original, final = score(left), score(right)
    law = case["law"]
    require(abs(original[law] - final[law] - float(case["worst"])) < 1e-7, "wrong loss")
    details = []
    for state, (a, b) in enumerate(zip(left, right, strict=True)):
        if a == b:
            continue
        menu = fit.menus[state]
        gaps = [
            fit.forecasts[name][state][menu.index(a)]
            - fit.forecasts[name][state][menu.index(b)]
            for name in names
        ]
        swapped = score(left[:state] + right[state : state + 1] + left[state + 1 :])
        details.append(
            (
                panel,
                index + 1,
                end,
                law,
                case["arm"],
                state,
                a,
                b,
                fit.counts[state][a],
                fit.counts[state][b],
                *gaps,
                original[law],
                final[law],
                swapped[law],
                swapped["old"],
                swapped["high"],
                swapped["low"],
            )
        )
    return table(
        "panel offset horizon law arm stock order final_order count final_count gap final_gap mean final_mean swap_mean swap_old swap_high swap_low",
        details,
    )
