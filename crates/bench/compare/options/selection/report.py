"""Audit held-out skill selection from frozen command maps and recompute the table."""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from functools import cache
from pathlib import Path

from bench.compare.options.commitment.commitment import GAMMA, LIMIT, law, require

SMALL = ["SFFF", "FHFH", "FFFH", "HFFG"]
LARGE = [
    "SFFFFFFF",
    "FFFFFFFF",
    "FFFHFFFF",
    "FFFFFHFF",
    "FFFHFFFF",
    "FHHFFFHF",
    "FHFFHFHF",
    "FFFHFFFG",
]
SHAPES = {
    "dry-standard": 16,
    "slippery-standard": 16,
    "slippery-large": 64,
    "moderate-open": 24,
    "moderate-middle": 24,
    "dry-cliff": 48,
    "slippery-cliff": 48,
    "key-visible": 6,
    "key-hidden": 6,
    "harvest": 6,
}


@cache
def outcomes(task, s, a):
    if task.endswith("cliff"):
        # Native cliff action IDs reverse the previous study's adapter.
        return law(task, s, 3 - a)
    if task.startswith("moderate-"):
        return law(task, s, a)
    if SHAPES[task] == 6:
        if s in (0, 1):
            t, r = (s + 1, 0) if a == 0 else (5, 0)
        elif task == "harvest":
            t, r = (5 - s, int(s == 2)) if a == 0 else (5, 0)
        elif (s, a) in [(2, 1), (3, 0), (4, 0)]:
            t, r = s + 1, int(s == 4)
        else:
            t, r = 5, 0
        return [(1.0, t, r, t == 5)]
    tiles = LARGE if task == "slippery-large" else SMALL
    n = len(tiles)
    x, y = s % n, s // n
    moves = [a] if task == "dry-standard" else [a - 1, a, a + 1]
    result = []
    for move in moves:
        dx, dy = [(-1, 0), (0, 1), (1, 0), (0, -1)][move % 4]
        t = s + dx + n * dy if 0 <= x + dx < n and 0 <= y + dy < n else s
        tile = tiles[t // n][t % n]
        result.append((1 / len(moves), t, int(tile == "G"), tile in "GH"))
    return result


def commands(task, state, libraries):
    key = 2 if task == "key-hidden" and state == 4 else state
    return tuple(labels[key] for labels in libraries)


def advance(row, active):
    """Keep a running controller until it terminates. Zero denotes the fallback."""
    if active and row[active - 1] not in "xg":
        return active
    return next((i for i, label in enumerate(row, 1) if label in "4567"), 0)


@cache
def value(task, labels, *others):
    n = 2 if SHAPES[task] == 6 else 4
    libraries = (labels, *others)
    for library in libraries:
        require(len(library) == SHAPES[task], "state count")
        require(set(library) <= set("xg0145" if n == 2 else "xg01234567"), "command")
    policy = {}
    for s in range(SHAPES[task]):
        row = commands(task, s, libraries)
        for active in range(len(libraries) + 1):
            skill = advance(row, active)
            actions = (int(row[skill - 1]) % 4,) if skill else range(n)
            policy[s, active] = skill, actions
    mass = {(36 if task.endswith("cliff") else 0, 0): 1.0}
    j = 0.0
    for i in range(LIMIT):
        future = defaultdict(float)
        for (s, active), w in mass.items():
            run, actions = policy[s, active]
            for a in actions:
                for p, t, reward, done in outcomes(task, s, a):
                    share = w * p / len(actions)
                    j += GAMMA**i * share * reward
                    if not done:
                        future[t, run] += share
        mass = future
    return j


def discovery(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    expected = {(t, b) for t in SHAPES for b in range(241, 273)}
    keys = {(r["task"], int(r["block"])) for r in rows}
    require(len(rows) == len(expected) and keys == expected, "discovery schedule")
    for r in rows:
        task = r["task"]
        fallback = value(task, "x" * SHAPES[task])
        for arm in "oek":
            raw = value(task, r[arm + "_labels"])
            gain = float(r[arm + "_evidence"])
            require(math.isfinite(gain), "discovery score")
            expected_j = raw if gain > 0 else fallback
            require(
                abs(float(r[arm + "_selected"]) - expected_j) < 1e-9, "discovery return"
            )
    print(path.name, len(rows), "fits")


def check(r):
    task = r["task"]
    uniform = value(task, "x" * SHAPES[task])
    split = r["o"] != "-" and r["k"] != "="
    live = r["o"] != "-" or r["k"] != "="
    steps, rows = int(r["steps"]), int(r["rows"])
    require(16 <= steps <= 16 * LIMIT and 0 < rows <= 16 * steps, "training")
    if r["teacher"] == "one":
        require(rows == steps * (2 if SHAPES[task] == 6 else 4), "one-step rows")
    expected = "u"
    raw = {"u": uniform}
    best = 0.0
    cost = 0
    errors = []
    for arm in "ok":
        label = r[arm]
        full, half, j, work, part = (
            r[arm + "_" + field] for field in ("full", "half", "j", "work", "cost")
        )
        if arm == "o" and label == "-":
            require(not (full or half or j or part) and work == "0", "absent")
            r["o_j"] = uniform
            continue
        if arm == "k" and label == "=":
            require(not (full or half or j or work or part), "duplicate")
            r["k_j"], r["k_work"] = r["o_j"], r["o_work"]
            continue
        require(set(label).intersection("4567") and "g" in label, "no skill")
        require(not split or r["o"] != r["k"], "distinct candidates")
        require(bool(half) == bool(part) == split, "reservation")
        require(512 <= int(work) <= 512 * LIMIT, "pair cost")
        if split:
            require(
                256 <= int(part) <= 256 * LIMIT
                and 256 <= int(work) - int(part) <= 256 * LIMIT,
                "half cost",
            )
        cost += int(part or work)
        score = float(half or full)
        require(math.isfinite(score) and math.isfinite(float(full)), "score")
        raw[arm] = value(task, label)
        errors.append(abs(float(j) - (raw[arm] if float(full) > 0 else uniform)))
        if score > best:
            best, expected = score, arm
    require(int(r["pairs"]) == 256 * int(live), "validation count")
    require(r["pick"] == expected and int(r["work"]) == cost, "decision or cost")
    errors.append(abs(float(r["j"]) - raw[expected]))
    require(all(error < 1e-9 for error in errors), "return")
    return max(errors)


def summary(group, task, teacher, first):
    row = {"task": task, "teacher": teacher, "first": first}
    live = [r for r in group if r["o"] != "-"]
    row["matched"] = len(live)
    row["split"] = sum(r["k"] != "=" for r in live)
    for field in ["o_j", "k_j", "j", "steps", "rows"]:
        row[field] = statistics.fmean(float(r[field]) for r in group)
    for field in ["o_work", "k_work", "work"]:
        row[field] = sum(int(r[field]) for r in group)
    row["matched_work"] = sum(int(r["work"]) for r in live)
    for name, sample, ref in [
        ("o", group, "o_j"),
        ("k", group, "k_j"),
        ("matched", live, "o_j"),
    ]:
        if not sample:
            continue
        ds = [float(r["j"]) - float(r[ref]) for r in sample]
        tolerances = [1e-10 * (1 + abs(float(r[ref]))) for r in sample]
        up = sum(d > tol for d, tol in zip(ds, tolerances, strict=True))
        down = sum(d < -tol for d, tol in zip(ds, tolerances, strict=True))
        n = up + down
        row[name + "_mean"] = statistics.fmean(ds)
        row[name + "_se"] = (
            statistics.stdev(ds) / math.sqrt(len(ds)) if len(ds) > 1 else ""
        )
        row[name + "_wins"] = up
        row[name + "_losses"] = down
        row[name + "_p"] = sum(math.comb(n, k) for k in range(up, n + 1)) / (2**n)
        row[name + "_reverse"] = sum(math.comb(n, k) for k in range(down, n + 1)) / (
            2**n
        )
        row[name + "_worst"] = min(ds)
        row[name + "_block"] = sample[ds.index(min(ds))]["block"]
    return row


def read(path, blocks):
    with path.open() as f:
        data = list(csv.DictReader(f))
    expected = {(t, b, m) for t in SHAPES for b in blocks for m in ("tree", "one")}
    keys = {(r["task"], int(r["block"]), r["teacher"]) for r in data}
    require(len(data) == len(expected) and keys == expected, "schedule")
    worst = 0
    for r in data:
        try:
            worst = max(worst, check(r))
        except Exception as ex:
            raise ValueError((r["task"], r["teacher"], r["block"])) from ex
    print(path.name, len(data), "rows, maximum error", worst)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    table = []
    for part, first in [("first", 301), ("second", 365)]:
        panel = read(args.archive / (part + ".csv"), range(first, first + 64))
        for teacher in ["tree", "one"]:
            for task in SHAPES:
                group = [
                    r for r in panel if r["task"] == task and r["teacher"] == teacher
                ]
                table.append(summary(group, task, teacher, first))
    out = args.archive / "summary.csv"
    if args.write:
        with out.open("w") as f:
            writer = csv.DictWriter(
                f, list(dict.fromkeys(k for r in table for k in r)), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(table)
    else:
        discovery(args.archive / "discovery.csv")
        with out.open() as f:
            archived = list(csv.DictReader(f))
        for r, s in zip(table, archived, strict=True):
            require(s.keys() >= r.keys(), "missing column")
            for k, v in s.items():
                x = r.get(k, "")
                require(
                    str(x) == v
                    or (
                        isinstance(x, float)
                        and math.isclose(x, float(v), abs_tol=1e-12, rel_tol=1e-12)
                    ),
                    k,
                )
    print(len(table), "summaries")
