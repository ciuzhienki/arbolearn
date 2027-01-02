"""Check the slot experiment against the support archive and summarize fresh fits.

See docs/performance/budget/slot-cross-protocol.md. Each reported observation
is a paired fit. In a contrast XY, changes to a policy compare Y minus X.
Interactions between laws compare the S-to-AB effect in X minus that in Y.
"""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

from action_cross import EPS, FITS, TASKS, require, summarize

PANELS = (9010, 9011)
FORMS = "nuem"
STEPS = ("nu", "ue", "em")
BUDGETS = (8, 128)
COUNTS = (
    "draws_a",
    "draws_b",
    "roots",
    "added_groups",
    "duplicates",
    "unequal",
    "extra",
    "collapsed",
)
HEADER = [
    "panel",
    "task",
    "seed",
    "law",
    "trust",
    *COUNTS,
    "bellman_error",
    *(f"{x}{b}_{k}" for x in FORMS for b in BUDGETS for k in ("rows", "j", "moves")),
]


class Run(NamedTuple):
    rows: int
    score: float
    moves: str


def count(value):
    require(
        isinstance(value, str) and value.isascii() and value.isdecimal(),
        "invalid count",
    )
    return int(value)


def changes(before, after):
    return sum(a != b for a, b in zip(before.moves, after.moves, strict=True))


def check_moves(moves, task):
    states, width, _, _ = TASKS[task]
    length = {"Lake": 16, "Cliff": 48, "Contracts": 9}[task]
    require(len(moves) == length, "policy length")
    for s, move in enumerate(moves):
        if s in states:
            require(move in "01234567"[:width], "illegal action")
        else:
            require(
                move == ("0" if task == "Contracts" else "x"),
                "forced or terminal action",
            )


def parse(row):
    panel, task, seed = count(row["panel"]), row["task"], count(row["seed"])
    law = row["law"]
    require(task in TASKS and law in ("S", "AB"), "unknown task or law")
    states, _, draws, scale = TASKS[task]
    require(0 <= seed - panel * 1000 < FITS, "wrong seed for panel")
    require(abs(float(row["trust"]) - scale) <= EPS, "wrong prior calibration")
    stats = {k: count(row[k]) for k in COUNTS}
    side = SimpleNamespace(**stats, bellman_error=float(row["bellman_error"]), runs={})
    require(side.draws_a == side.draws_b == draws, "observation count")
    require(side.roots == len(states), "root count")
    require(0 <= side.bellman_error <= EPS, "one-step backup discrepancy")
    duplicates = side.duplicates + side.extra
    require(
        duplicates <= {"Lake": 4, "Cliff": 6, "Contracts": 0}[task],
        "too many duplicates",
    )
    require(
        side.unequal <= side.duplicates and side.collapsed <= duplicates, "slot counts"
    )
    for form in FORMS:
        for budget in BUDGETS:
            name = f"{form}{budget}_"
            run = Run(
                count(row[name + "rows"]), float(row[name + "j"]), row[name + "moves"]
            )
            require(side.roots <= run.rows <= budget * side.roots, "invalid work")
            require(abs(run.score) <= 1000 + EPS, "invalid return")
            check_moves(run.moves, task)
            side.runs[form, budget] = run
    for (x, y), changed in zip(
        (*STEPS, "nm"),
        (side.unequal, side.extra, duplicates, side.duplicates),
        strict=True,
    ):
        if changed == 0:
            for b in BUDGETS:
                require(side.runs[x, b] == side.runs[y, b], f"changed control {x}{y}")
    return (panel, task, seed), law, side


def check_pair(s, ab):
    require(ab.extra == 0, "AB layout changed")
    require(s.duplicates + s.extra == ab.duplicates, "slot mismatch")
    require(s.collapsed == ab.collapsed, "different collapsed row counts")
    require(s.added_groups == ab.added_groups, "different new event counts")
    scores = {}
    for side in (s, ab):
        for run in side.runs.values():
            other = scores.setdefault(run.moves, run.score)
            require(other == run.score, "same policy scored differently")


def measures(s, ab):
    out = {"added_groups": s.added_groups}
    for law, side in (("S", s), ("AB", ab)):
        for label in ("duplicates", "unequal", "extra", "collapsed", "bellman_error"):
            out[f"{law}_{label}"] = getattr(side, label)
        for x in FORMS:
            prefix = f"{law}_{x}"
            early, late = (side.runs[x, b] for b in BUDGETS)
            out[prefix + "_loss"] = max(0.0, early.score - late.score)
            for b, run in zip(BUDGETS, (early, late), strict=True):
                out[f"{prefix}_rows{b}"] = run.rows
                out[f"{prefix}_j{b}"] = run.score
        for x, y in (*STEPS, "nm"):
            for b in BUDGETS:
                before, after = side.runs[x, b], side.runs[y, b]
                out[f"{law}_{x}{y}_moves{b}"] = changes(before, after)
                out[f"{law}_{x}{y}_gain{b}"] = after.score - before.score

    for x in FORMS:
        out["R_" + x] = out[f"S_{x}_loss"] - out[f"AB_{x}_loss"]
        for b in BUDGETS:
            out[f"G{b}_{x}"] = ab.runs[x, b].score - s.runs[x, b].score
    for effect in ("R_", "G8_", "G128_"):
        for x, y in (*STEPS, "nm"):
            out[effect + x + y] = out[effect + x] - out[effect + y]
        parts = math.fsum(out[effect + pair] for pair in STEPS)
        require(abs(parts - out[effect + "nm"]) <= EPS, "inconsistent interaction")
    return out


def history(stream):
    """Identify old fits by the preregistered condition, never by score."""
    panels = (8980, 8981)
    seen = set()
    selected = {}
    for row in csv.DictReader(stream, strict=True):
        panel, task, seed = key = count(row["panel"]), row["task"], count(row["seed"])
        require(
            panel in panels
            and task in TASKS
            and 0 <= seed - panel * 1000 < FITS
            and key not in seen,
            "unexpected archived case",
        )
        seen.add(key)
        extra = count(row["added_outcomes"]) - count(row["s_added_outcomes"])
        require(extra in (0, 1), "unexpected archived multiplicity")
        if extra:
            selected[key] = row
    require(len(seen) == FITS * len(TASKS) * len(panels), "incomplete support archive")
    require(len(selected) == 12, "incomplete support replay")
    return selected


def check_reference(ref, sides):
    require(sides["S"].extra == 1, "historical replay did not restore one duplicate")
    require(
        abs(float(ref["trust"]) - TASKS[ref["task"]][3]) <= EPS,
        "historical calibration",
    )
    for law, side in sides.items():
        for k in ("roots", "draws_a", "draws_b", "added_groups"):
            require(getattr(side, k) == count(ref[k]), f"historical {k}")
        for budget in BUDGETS:
            run = side.runs["n", budget]
            stem = law.lower() + str(budget)
            require(run.rows == count(ref[stem + "_rows"]), "historical work")
            require(
                abs(run.score - float(ref[stem + "_j"])) <= EPS, "historical return"
            )
        changed = changes(*(side.runs["n", b] for b in BUDGETS))
        require(
            changed == count(ref[law.lower() + "_changes"]), "historical budget changes"
        )
    for b in BUDGETS:
        changed = changes(sides["S"].runs["n", b], sides["AB"].runs["n", b])
        require(changed == count(ref[f"sab_changed{b}"]), "historical model changes")


def analyze(stream, archive):
    old = history(archive)
    reader = csv.reader(stream, strict=True)
    require(next(reader, None) == HEADER, "unexpected slot experiment header")
    paired = defaultdict(dict)
    for fields in reader:
        try:
            key, law, side = parse(dict(zip(HEADER, fields, strict=True)))
            require(key[0] in PANELS or key in old, "unexpected fit")
            require(law not in paired[key], "duplicate law")
        except ValueError as exc:
            raise ValueError(f"line {reader.line_num}: {exc}") from exc
        paired[key][law] = side
    groups = defaultdict(dict)
    for (panel, task, seed), sides in paired.items():
        try:
            require(len(sides) == 2, "unpaired fit")
            check_pair(sides["S"], sides["AB"])
            if panel in PANELS:
                groups[panel, task][seed] = measures(sides["S"], sides["AB"])
            else:
                check_reference(old.pop((panel, task, seed)), sides)
        except ValueError as exc:
            raise ValueError(f"{task} {seed}: {exc}") from exc
    require(not old, "missing archived fit")
    table = []
    for panel in PANELS:
        for task in TASKS:
            cases = groups[panel, task]
            require(len(cases) == FITS, f"incomplete group {panel} {task}")
            for metric in next(iter(cases.values())):
                data = {seed: [case[metric]] for seed, case in cases.items()}
                row = {"panel": panel, "task": task, "metric": metric}
                table.append(row | summarize(data))
    return table


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases", type=Path)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args(argv)
    try:
        with (
            args.cases.open(encoding="utf-8", newline="") as cases,
            args.archive.open(encoding="utf-8", newline="") as archive,
        ):
            table = analyze(cases, archive)
    except (ValueError, OSError, KeyError, TypeError, csv.Error, OverflowError) as exc:
        cli.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)


if __name__ == "__main__":
    main()
