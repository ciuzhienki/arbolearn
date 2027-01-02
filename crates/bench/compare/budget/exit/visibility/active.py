"""Reproduce the 9040/9041 paired validation and the post-hoc tie comparison."""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, variance

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from action_cross import EPS, FITS, KEY, TASKS, require, summarize
from slot_cross import check_moves, count
from visibility import envelope

ARMS = [
    "raw",
    "clock",
    "model",
    "active",
    "independent",
    "fullclock",
    "full",
    "raw256",
    "fullclock256",
]
WORK = [
    "common",
    "prepare",
    "draws",
    "hits",
    "prefix",
    "suffix",
    "model_rows",
    "slots",
    "all_rows",
    "all_slots",
    "real256",
]
SUPPORT = ["s_min", "s_max", "s_end", "t_min", "t_max", "t_end"]
HEADER = [*KEY, "pair", "left", "right", "s_j", "t_j", *WORK, "chosen", *ARMS, *SUPPORT]


def parse(key, text):
    if key in ("task", "left", "right", "pair", "chosen"):
        return text
    if key in ("panel", "seed", *WORK):
        return count(text)
    if key.endswith("_end"):
        require(text in ("true", "false"), "terminal flag")
        return text == "true"
    value = float(text)
    require(math.isfinite(value), "nonfinite record")
    return value


def check(x):
    task = x["task"]
    require(task in TASKS and x["pair"] in ("sm", "sc"), "unknown comparison")
    for name in ("left", "right"):
        check_moves(x[name], task)
    require(x["draws"] == (TASKS[task][2] if x["pair"] == "sc" else 0), "fresh block")
    require(
        x["chosen"] == "".join("1" if x[a] > 0 else "0" for a in ARMS), "strict signs"
    )
    require(0 <= x["hits"] <= 128 and 2 * x["hits"] <= x["suffix"], "hit count")
    require(x["model_rows"] <= x["prefix"], "overspent prefix")
    require(x["model_rows"] <= x["all_rows"] <= 2 * x["suffix"], "invalid calls")
    require(
        x["model_rows"] <= x["slots"] <= x["all_slots"] <= 3 * x["all_rows"],
        "slot count",
    )
    require(x["real256"] >= x["prefix"] + x["suffix"], "missing calls")
    require(
        abs(x["active"] + x["raw"] - x["clock"] - x["model"]) < EPS, "unmatched draws"
    )
    if x["left"] == x["right"]:
        require(x["s_j"] == x["t_j"] and x["real256"] == 0, "identical policies")
    if not x["hits"]:
        require(all(x[a] == 0 for a in ARMS[:7]), "gain without disagreement")
    if task == "Contracts":
        require(x["prefix"] == 0, "unexpected prefix")
    if not x["model_rows"]:
        require(all(x[a] == x["raw"] for a in ARMS[1:5]), "correction without credit")


def panels(stream):
    data = defaultdict(dict)
    reader = csv.reader(stream, strict=True)
    require(next(reader, None) == HEADER, "unexpected active validation header")
    for row in reader:
        x = {k: parse(k, v) for k, v in zip(HEADER, row, strict=True)}
        check(x)
        group = data[x["task"], x["panel"], x["pair"]]
        require(x["seed"] not in group, "duplicate fit")
        group[x["seed"]] = x
    require(len(data) == 12, "panel count")
    for task in TASKS:
        for panel in (9040, 9041):
            for pair in ("sm", "sc"):
                rows = data[task, panel, pair]
                start = panel * 1000
                require(rows.keys() == set(range(start, start + FITS)), "missing fit")
                yield {"task": task, "panel": panel, "pair": pair}, list(rows.values())


def report(rows):
    def delta(x):
        return x["t_j"] - x["s_j"]

    def gain(x, arm):
        return delta(x) if x[arm] > 0 else 0.0

    effects = summarize({x["seed"]: [gain(x, "active") - gain(x, "raw")] for x in rows})
    gains = {a: fmean(gain(x, a) for x in rows) for a in ARMS}
    direct = fmean(map(delta, rows))
    real = fmean(x["prefix"] + x["suffix"] for x in rows)
    naive = real + fmean(x["prefix"] for x in rows)
    cap = real + fmean(x["model_rows"] for x in rows)
    extra = fmean(x["real256"] for x in rows)
    # All candidates are frozen. The fixed choices spend no validation steps.
    options = [(0, 0.0), (0, direct)]
    options.extend((real, gains[a]) for a in ("raw", "clock", "fullclock"))
    options.extend((extra, gains[a]) for a in ("raw256", "fullclock256"))
    ties = [x for x in rows if x["raw"] == 0 and x["model_rows"] > 0]
    switched = [x for x in ties if x["active"] > 0]
    m, n = len(switched), len(ties)
    shuffled = m * fmean(map(delta, ties)) / FITS if n else 0.0
    spread = (
        math.sqrt(m * (1 - m / n) * variance(map(delta, ties))) / FITS if n > 1 else 0.0
    )
    worst = min((x for x in switched if delta(x) < -EPS), key=delta, default=None)
    support = sum(
        all(x[p + "_min"] == x[p + "_max"] == -1 and x[p + "_end"] for p in "st")
        for x in rows
    )
    return {
        "direct": direct,
        **gains,
        "effect": effects["mean"],
        "se": effects["se"],
        "drop_low": effects["min_mean_omit_one"],
        "raw_harm": sum(gain(x, "raw") < -EPS for x in rows),
        "active_harm": sum(gain(x, "active") < -EPS for x in rows),
        "eligible_ties": n,
        "switches": m,
        "harm": sum(delta(x) < -EPS for x in switched),
        "tie_gain": math.fsum(map(delta, switched)) / FITS,
        "shuffle": shuffled,
        "shuffle_sd": spread,
        "worst_seed": worst["seed"] if worst else None,
        "worst_gain": delta(worst) if worst else None,
        "unit_steps_with_exit": support,
        "naive": naive,
        "shared": real,
        "cost": cap,
        "saving": 1 - real / naive if naive else 0.0,
        "gap": gains["active"] - envelope(options, cap),
        "slot_over": sum(x["slots"] > x["prefix"] for x in rows),
        "zero_mse": fmean(delta(x) ** 2 for x in rows),
        **{
            a + "_mse": fmean((x[a] - delta(x)) ** 2 for x in rows)
            for a in ("raw", "active", "fullclock", "full")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.csv.open(newline="", encoding="utf8") as stream:
        result = [meta | report(rows) for meta, rows in panels(stream)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)


if __name__ == "__main__":
    main()
