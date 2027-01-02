"""Verify paired slot-cost panels and print all results. Python standard library only."""

import csv
import statistics
import sys
from pathlib import Path

MODES = ("Sequential", "BySlot", "Shared")
CELLS = (
    ("cart", 8, 16),
    ("pendulum", 8, 16),
    ("pendulum", 48, 4),
    ("binary", 8, 16),
    ("binary-safe", 8, 16),
)
BLOCKS = ("first", "second", "third", "fourth")


def read(path):
    out = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            key = (
                row.pop("task"),
                row.pop("scenario"),
                int(row.pop("width")),
                int(row.pop("rounds")),
                int(row.pop("seed")),
            )
            assert key not in out
            out[key] = {k: int(v) for k, v in row.items()}
    assert len(out) == len(CELLS) * len(MODES) * 32
    return out


def check(key, r):
    task, mode, width, rounds, _ = key
    assert 0 <= r["winner"] < width
    assert width <= r["paid"] <= r["requested"] <= r["visits"] == width * rounds
    assert r["requested"] % width == 0
    assert r["paid"] <= r["steps"] <= r["round_steps"] <= r["full_steps"]
    assert r["round_steps"] - r["steps"] >= r["requested"] - r["paid"]
    assert r["full_steps"] - r["round_steps"] >= r["visits"] - r["requested"]
    assert 0 <= r["after_skip"] < r["paid"]
    if r["paid"] == r["requested"]:
        assert r["after_skip"] == 0
    for k in ("later_alias", "nonfirst_tie", "changed_action"):
        assert r[k] in (0, 1)
    if mode == "Shared":
        assert r["later_alias"] == 0
    if r["later_alias"] or r["nonfirst_tie"]:
        assert r["winner"] > 0
    if task != "cart":
        cost = 200 if task == "pendulum" else 1
        for calls, steps in (
            ("paid", "steps"),
            ("requested", "round_steps"),
            ("visits", "full_steps"),
        ):
            assert r[calls] * cost == r[steps]
    if mode == "Sequential" and task.startswith("binary"):
        assert 0 <= r["compressed"] < width
        if r["compressed"] != r["winner"]:
            assert r["after_skip"] > 0
        else:
            assert r["changed_action"] == 0
    else:
        assert r["compressed"] == -1 and r["changed_action"] == 0


def summarize(source, label, start, out, cases):
    rows = read(source / (label + ".csv"))
    for key, r in sorted(rows.items()):
        check(key, r)
        if r["paid"] == r["requested"] or 0 <= r["compressed"] != r["winner"]:
            cases.writerow(
                [
                    *key,
                    r["winner"],
                    r["visits"],
                    r["requested"],
                    r["paid"],
                    r["compressed"],
                    r["changed_action"],
                ]
            )
        task, mode, width, rounds, seed = key
        if task == "binary-safe":
            other = rows["binary", mode, width, rounds, seed]
            assert r["winner"] == other["winner"]
            assert r["paid"] <= other["paid"]
    for task, width, rounds in CELLS:
        for mode in MODES:
            g = [
                rows[task, mode, width, rounds, seed]
                for seed in range(start, start + 32)
            ]
            fields = (
                "visits",
                "requested",
                "paid",
                "full_steps",
                "round_steps",
                "steps",
            )
            visits, requested, paid, full, whole, steps = [
                sum(x[k] for x in g) for k in fields
            ]
            extra = [x["round_steps"] - x["steps"] for x in g]
            saved = [x["full_steps"] - x["steps"] for x in g]
            out.writerow(
                [
                    label,
                    task,
                    mode,
                    width,
                    rounds,
                    sum(x > 0 for x in extra),
                    sum(x == 0 for x in saved),
                    visits,
                    requested,
                    paid,
                    full,
                    whole,
                    steps,
                    f"{1 - paid / visits:.6f}",
                    f"{1 - whole / full:.6f}",
                    f"{1 - steps / full:.6f}",
                    f"{(whole - steps) / full:.6f}",
                    f"{statistics.mean(saved):.2f}",
                    f"{statistics.stdev(saved) / 32**0.5:.2f}",
                    f"{statistics.mean(extra):.2f}",
                    f"{statistics.stdev(extra) / 32**0.5:.2f}",
                    sum(x["later_alias"] for x in g),
                    sum(x["nonfirst_tie"] for x in g),
                    sum(x["after_skip"] for x in g),
                    sum(0 <= x["compressed"] != x["winner"] for x in g),
                    sum(x["changed_action"] for x in g),
                ]
            )


out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    [
        "block",
        "task",
        "scenario",
        "width",
        "rounds",
        "improved",
        "no_saving",
        "visits",
        "requested",
        "paid",
        "full_steps",
        "round_steps",
        "steps",
        "saved_visits",
        "round_fraction",
        "saved_steps",
        "additional_fraction",
        "saved_mean",
        "saved_se",
        "extra_mean",
        "extra_se",
        "later_alias",
        "nonfirst_tie",
        "after_skip",
        "compressed_errors",
        "changed_action",
    ]
)
with Path(sys.argv[2]).open("w", newline="") as f:
    exceptions = csv.writer(f, lineterminator="\n")
    exceptions.writerow(
        [
            "task",
            "scenario",
            "width",
            "rounds",
            "seed",
            "winner",
            "visits",
            "requested",
            "paid",
            "compressed",
            "changed_action",
        ]
    )
    for i, label in enumerate(BLOCKS):
        summarize(Path(sys.argv[1]), label, 28_491_000 + 1000 * i, out, exceptions)
