"""Audit replay_budget --counts and optional --matched CSVs. Pair by seed."""

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from contextlib import ExitStack
from functools import cache
from itertools import product
from statistics import fmean, stdev

from replay_cadence import STREAMS, TASKS, contrast

HEADER = (
    "task,collection,seed,variant,rows,draws,updates,states,pairs,legal_pairs,"
    "first_positive,positive,reward_sum,mean_epsilon,mean_probability,mean_alpha,"
    "half_return,final_return,half_policy,final_policy"
).split(",")
REFERENCE = ["reference_epsilon", "reference_alpha"]
SEEDS = 64
STARTS = {"counts": 83_000, "matched": 83_100}
ROWS, DRAWS, UPDATES = 4096, 8192, 512
VARIANTS = {
    "counts": ("Fixed", "Explore", "Rate", "Both"),
    "matched": ("Fixed", "Explore", "MatchedExplore", "Rate", "MatchedRate"),
}
LAKE = tuple(4 if c in "SF" else 0 for c in "SFFFFHFHFFFHHFFG")
WIDTHS = {
    "dry": LAKE,
    "ice": LAKE,
    "slippery": (4,) * 37 + (0,) * 11,
    "inventory": tuple(min(4, 12 - i) + 1 for i in range(13)),
}


def outcomes(task, state, action):
    """Independent one-step model for the four frozen-policy evaluations."""
    if task == "inventory":
        ready = state + action
        for demand, probability in enumerate((0.1, 0.25, 0.35, 0.2, 0.1)):
            sold = min(ready, demand)
            left = ready - sold
            cost = 0.55 * action + 0.15 * left + 0.3 * (demand - sold)
            yield left, probability, sold - cost - (0.2 if action else 0)
        return
    cliff = task == "slippery"
    cols = 12 if cliff else 4
    row, col = divmod(state, cols)
    direction = 3 - action if cliff else action
    success = 1 if task == "dry" else 1 / 3
    side = (1 - success) / 2
    for offset, probability in ((-1, side), (0, success), (1, side)):
        if not probability:
            continue
        dr, dc = ((0, -1), (1, 0), (0, 1), (-1, 0))[(direction + offset) % 4]
        dest = min(3, max(0, row + dr)) * cols + min(cols - 1, max(0, col + dc))
        if cliff and 37 <= dest < 47:
            yield 36, probability, -100
        else:
            yield dest, probability, -1 if cliff else int(dest == 15)


@cache
def score(task, policy):
    """Propagate probability mass for 100 steps. Terminal states drop out."""
    edges = []
    for width, code in zip(WIDTHS[task], policy, strict=True):
        if code not in ("01234"[:width] if width else "x"):
            raise ValueError("illegal policy action")
        edges.append(tuple(outcomes(task, len(edges), int(code))) if width else ())
    mass = [0.0] * len(edges)
    mass[{"inventory": 6, "slippery": 36}.get(task, 0)] = 1.0
    total = 0.0
    for _ in range(100):
        after = [0.0] * len(edges)
        for state, weight in enumerate(mass):
            if weight:
                for dest, probability, reward in edges[state]:
                    flow = weight * probability
                    total += flow * reward
                    after[dest] += flow
        mass = after
    return total


def parse(row):
    for key in ("seed", *HEADER[4:12]):
        value = row[key]
        if key == "first_positive" and value == "":
            row[key] = None
        elif re.fullmatch("[0-9]+", value):
            row[key] = int(value)
        else:
            raise ValueError(f"invalid integer {key}")
    for key in (*HEADER[12:18], *REFERENCE):
        if key not in row:
            continue
        value = row[key]
        behavior = key in ("mean_epsilon", "mean_probability")
        if behavior and row["collection"] == "Coverage":
            if value:
                raise ValueError(f"coverage reported {key}")
            row[key] = None
            continue
        if not re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", value):
            raise ValueError(f"invalid number {key}")
        row[key] = float(value)
        if not math.isfinite(row[key]):
            raise ValueError(f"nonfinite {key}")


def check_stream(row):
    task = row["task"]
    widths = sorted(filter(bool, WIDTHS[task]), reverse=True)
    states, pairs = row["states"], row["pairs"]
    if (
        (row["rows"], row["draws"], row["updates"]) != (ROWS, DRAWS, UPDATES)
        or row["legal_pairs"] != sum(widths)
        or not 1 <= states <= len(widths)
        or not states <= pairs <= sum(widths[:states])
        or (row["collection"] == "Coverage" and pairs != sum(widths))
    ):
        raise ValueError("inconsistent work or visit counts")
    first, count, reward = row["first_positive"], row["positive"], row["reward_sum"]
    if (first is None) != (count == 0) or (
        first is not None and not 1 <= first <= ROWS - count + 1
    ):
        raise ValueError("inconsistent positive count or first row")
    if task == "slippery":
        falls = (-reward - ROWS) / 99
        valid = count == 0 and falls.is_integer() and 0 <= falls <= ROWS
    elif task == "inventory":
        valid = -4.2 * (ROWS - count) <= reward <= 4 * count
    else:
        valid = reward == count
    if not valid:
        raise ValueError("inconsistent reward sum")


@cache
def count_mean(events, bins, width):
    # Per-bin increments decrease with visits. Even allocation maximizes
    # the total at this width. Concentrating all events minimizes it.
    q, r = divmod(events, bins)
    complete = sum(math.sqrt(width / (width + i)) for i in range(q))
    return (bins * complete + r * math.sqrt(width / (width + q))) / events


def check_settings(row, reference):
    if reference and tuple(row[k] for k in REFERENCE) != reference:
        raise ValueError("wrong frozen reference")
    variant = row["variant"]
    alpha = row["mean_alpha"]
    if variant in ("Rate", "Both"):
        low = count_mean(DRAWS, 1, 1)
        high = count_mean(DRAWS, row["pairs"], 1)
        if not low - 1e-12 <= alpha <= high + 1e-12:
            raise ValueError("impossible count rate")
    elif alpha != (reference[1] if variant == "MatchedRate" else 0.2):
        raise ValueError("wrong constant rate")
    if row["collection"] == "Coverage":
        return
    epsilon, probability = row["mean_epsilon"], row["mean_probability"]
    widths = list(filter(bool, WIDTHS[row["task"]]))
    if variant in ("Explore", "Both"):
        low = count_mean(ROWS, 1, min(widths))
        high = count_mean(ROWS, row["states"], max(widths))
        if not low - 1e-12 <= epsilon <= high + 1e-12:
            raise ValueError("impossible count exploration")
    else:
        fixed = reference[0] if variant == "MatchedExplore" else 0.15
        # Each row contributes the same epsilon to a running floating sum.
        if abs(epsilon - fixed) > 1e-12:
            raise ValueError("wrong constant exploration")
    low = epsilon / max(widths)
    high = 1 - epsilon + epsilon / min(widths)
    if not 0 < probability <= 1 or not low - 1e-12 <= probability <= high + 1e-12:
        raise ValueError("impossible behavior probability")


def check_coverage(block):
    if len({tuple(r[k] for k in HEADER[7:13]) for r in block.values()}) != 1:
        raise ValueError("coverage input changed")
    controls = (("Explore", "Fixed"), ("Both", "Rate"), ("MatchedExplore", "Fixed"))
    for name, base in controls:
        if name in block and any(
            v != block[base][k] for k, v in block[name].items() if k != "variant"
        ):
            raise ValueError("behavior changed a coverage fit")


def group(source, panel, references=None):
    if (panel == "matched") != (references is not None):
        raise ValueError("matched data requires counts calibration")
    reader = csv.reader(source, strict=True)
    fields = HEADER + (REFERENCE if panel == "matched" else [])
    if next(reader, None) != fields:
        raise ValueError(f"unexpected {panel} header")
    start = STARTS[panel]
    names = VARIANTS[panel]
    groups = defaultdict(lambda: defaultdict(dict))
    for values in reader:
        try:
            row = dict(zip(fields, values, strict=True))
            parse(row)
            task, stream = row["task"], row["collection"]
            seed, name = row["seed"], row["variant"]
            if task not in TASKS or stream not in STREAMS or name not in names:
                raise ValueError("unknown task, collection or variant")
            block = groups[task, stream][seed]
            if not start <= seed < start + SEEDS or name in block:
                raise ValueError("unknown seed or duplicate variant")
            check_stream(row)
            check_settings(row, references[task] if references is not None else None)
            for point in ("half", "final"):
                expected = score(task, row[point + "_policy"])
                if abs(row[point + "_return"] - expected) > 1e-9:
                    raise ValueError(f"incorrect {point} return")
            block[name] = row
        except ValueError as exc:
            raise ValueError(f"{panel} line {reader.line_num}: {exc}") from exc
    for task, stream in product(TASKS, STREAMS):
        for seed in range(start, start + SEEDS):
            block = groups[task, stream][seed]
            if block.keys() != set(names):
                raise ValueError(f"incomplete {panel} {task} {stream} {seed}")
            if stream == "Coverage":
                check_coverage(block)
    return groups


def calibrate(groups):
    """Match the Rust accumulation order exactly, even for reordered input."""
    references = {}
    for task in TASKS:
        seeds = groups[task, "Online"]
        epsilon = alpha = 0.0
        for seed in sorted(seeds):
            epsilon += seeds[seed]["Explore"]["mean_epsilon"]
            alpha += seeds[seed]["Rate"]["mean_alpha"]
        references[task] = epsilon / SEEDS, alpha / SEEDS
    return references


def comparisons(panel, stream):
    if panel == "counts" and stream == "Online":
        yield "Both", "Fixed"
        yield "Both", "Rate"
        yield "Both", "Explore"
    for variant in (("Explore", "Rate") if stream == "Online" else ("Rate",)):
        if panel == "matched":
            yield variant, "Matched" + variant
            yield "Matched" + variant, "Fixed"
        yield variant, "Fixed"


def summary(key, seeds, first, second, reference):
    result = contrast(key, seeds, first, second)
    result.update(zip(REFERENCE, reference, strict=True))
    for side, name in (("first", first), ("second", second)):
        for field in ("mean_epsilon", "mean_alpha"):
            values = [r[name][field] for r in seeds.values()]
            result[f"{field}_{side}"] = "" if values[0] is None else fmean(values)
    worst, seed = min(
        (r[first]["reward_sum"] - r[second]["reward_sum"], seed)
        for seed, r in seeds.items()
    )
    result["worst_reward_seed"] = seed if worst < -1e-10 else ""
    result["worst_reward_delta"] = format(worst, ".12g")
    for field in ("final_return", "reward_sum"):
        mean = se = ""
        if (first, second) == ("Both", "Fixed"):
            interaction = [
                (r["Both"][field] - r["Explore"][field])
                - (r["Rate"][field] - r["Fixed"][field])
                for r in seeds.values()
            ]
            mean = format(fmean(interaction), ".12g")
            se = format(stdev(interaction) / math.sqrt(len(seeds)), ".12g")
        result[field + "_interaction"] = mean
        result[field + "_interaction_se"] = se
    return result


def report(counts, destination, matched=None):
    panels = {"counts": group(counts, "counts")}
    references = calibrate(panels["counts"])
    if matched is not None:
        panels["matched"] = group(matched, "matched", references)
    rows = [
        summary((panel, task, stream), groups[task, stream], a, b, references[task])
        for panel, groups in panels.items()
        for task, stream in product(TASKS, STREAMS)
        for a, b in comparisons(panel, stream)
    ]
    writer = csv.DictWriter(destination, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("counts")
    cli.add_argument("matched", nargs="?")
    args = cli.parse_args()
    try:
        with ExitStack() as files:
            counts = files.enter_context(
                open(args.counts, encoding="utf-8", newline="")
            )
            matched = None
            if args.matched:
                matched = files.enter_context(
                    open(args.matched, encoding="utf-8", newline="")
                )
            report(counts, sys.stdout, matched)
    except (OSError, ValueError, csv.Error) as error:
        cli.error(str(error))
