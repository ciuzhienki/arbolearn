# usage: python3 -BS review.py --records DIRECTORY [--write DIRECTORY] [--retrained]
"""Audit every fit, verify the supporting tables, and print the planned comparisons."""

import argparse
import json
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

from audit import audit
from records import (
    BUDGETS,
    HERE,
    LOSSES,
    PANELS,
    TASKS,
    canonical,
    cases,
    development,
    digest,
    manifest,
    require,
    scope,
    seeds,
    validation,
    verify,
)
from tables import matrix, numerical, schedules, summary

FILES = sorted(
    [f"{panel}.jsonl.xz" for panel in PANELS]
    + [f"{panel}-cost.json" for panel in PANELS]
    + ["development.json", "validation.json"]
)


def check(folder, retrained):
    require(folder.is_dir(), f"missing stream records directory {folder}")
    paths = {p.name for p in folder.iterdir()}
    missing = set(FILES) - paths
    require(not missing, f"incomplete stream archive, missing {sorted(missing)}")
    require(paths == set(FILES), "unexpected stream records")
    integrity = manifest(folder, FILES)
    if not retrained:
        require(
            integrity == (HERE / "records.sha256").read_text(),
            "stream archive digest mismatch",
        )
        verify(HERE / "selection.sha256", folder)
    verify(HERE / "collector.sha256", HERE)
    verify(HERE / "analysis.sha256", HERE)
    source = (HERE / "worker.sha256").read_text().split()[0]
    identifiers = set()
    for panel, n in PANELS.items():
        cost = json.loads((folder / f"{panel}-cost.json").read_bytes())
        require(
            cost["panel"] == panel and cost["seeds"] == n and cost["jobs"] > 0,
            "cost metadata",
        )
        identifiers.add((cost["source"], cost["worker"]))
        require(cost["source"] == source, "unknown worker inputs")
        for name in ("wall_s", "controller_s", "child_user_s", "child_system_s"):
            require(math.isfinite(cost[name]) and cost[name] >= 0, "invalid CPU time")
        require(cost["wall_s"] > 0 and cost["child_user_s"] > 0, "missing timing")
        require(cost["sha256"] == digest(folder / f"{panel}.jsonl.xz"), "cost linkage")
        template = (
            digest(folder / "development.json") if panel != "development" else None
        )
        selected = digest(folder / "validation.json") if panel in ("a", "b") else None
        require(
            cost["templates"] == template and cost["selection"] == selected,
            "unmatched controls",
        )
    require(len(identifiers) == 1, "mixed builds")


def analyze(folder, retrained=False):
    check(folder, retrained)
    bases = seeds(HERE / "seeds.tsv")
    plan = development(folder, bases)
    final = validation(folder, bases, plan)
    for panel, choices in (("development", plan), ("validation", final)):
        require(
            canonical(choices) == (folder / f"{panel}.json").read_bytes(),
            f"changed {panel} selection",
        )

    groups = defaultdict(list)
    for panel in PANELS:
        fits = policies = 0
        tables = plan if panel != "development" else None
        for task, row in cases(folder, panel, bases):
            for run in audit(task, row, tables):
                if panel in ("a", "b"):
                    groups[scope(task, run.loss, run.end)].append(run)
                fits += int(run.end == BUDGETS[-1])
                policies += len(run.outcomes)
        count = PANELS[panel] * len(TASKS) * len(LOSSES)
        require(
            fits == count and policies == count * (62 if not tables else 66),
            "incomplete replay",
        )
        print(
            f"{panel} checked {fits} fits and {policies} readouts",
            file=sys.stderr,
            flush=True,
        )
    for task, loss, end in product(TASKS, LOSSES, BUDGETS):
        require(
            len(groups[scope(task, loss, end)]) == PANELS["a"] + PANELS["b"],
            "missing pairs",
        )

    return {
        "metrics.tsv": matrix(groups, final["winners"]),
        "schedules.tsv": schedules(groups),
        "numerical.tsv": numerical(groups),
        "summary.tsv": summary(groups, final["winners"]),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="python3 -BS review.py --records DIRECTORY [--write DIRECTORY] [--retrained]",
    )
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument(
        "--write", type=Path, help="emit all tables in a fresh directory"
    )
    parser.add_argument(
        "--retrained",
        action="store_true",
        help="review fresh outputs with their new run metadata",
    )
    args = parser.parse_args()
    if args.retrained and not args.write:
        parser.error(
            "a new fit needs --write to separate its tables from the original review"
        )
    try:
        result = analyze(args.records, args.retrained)
        if args.write:
            args.write.mkdir(parents=True, exist_ok=False)
            for name, data in result.items():
                (args.write / name).write_text(data)
        else:
            for name, data in result.items():
                if name != "summary.tsv":
                    require((HERE / name).read_text() == data, f"changed table {name}")
        sys.stdout.write(result["summary.tsv"])
    except (OSError, ValueError, KeyError, EOFError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
