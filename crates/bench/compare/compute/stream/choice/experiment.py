"""Seed separation, fixed selections, and the compact replay format."""

import json
import lzma
import sys
from pathlib import Path

DIR = Path(__file__).resolve().parent
STREAM = DIR.parent
GUARD = STREAM / "guard"
sys.path.insert(0, str(STREAM))

from records import (
    BUDGETS,
    FIXED,
    TASKS,
    canonical,
    digest,
    require,
    scope,
    seeds,
    verify,
)

CALIBRATION = {"development": 96, "validation": 96}
BLIND = {"a": 384, "b": 384}
PANELS = CALIBRATION | BLIND
LEGAL = tuple(TASKS)
CONTROLS = ("fixed", "ema_swa", "uniform", "pooled", "exchange")
TOLERANCE = 1e-10


def reveal(path):
    verify(GUARD / "commitment.sha256", GUARD)
    require(
        (DIR / "commitment.sha256").read_text() == f"{digest(path)}  seeds.tsv\n",
        "wrong blind seed reveal",
    )
    used = {x for pair in seeds(STREAM / "seeds.tsv").values() for x in pair}
    result = {}
    for source, expected in (
        (GUARD / "seeds.tsv", CALIBRATION | {"a": 512, "b": 512}),
        (path, BLIND),
    ):
        for line, (name, n) in zip(
            source.read_text().splitlines(), expected.items(), strict=True
        ):
            label, left, right, count = line.split("\t")
            require((label, int(count)) == (name, n), "seed panel")
            for base in (int(left), int(right)):
                require(
                    base in range(10**14, 9 * 10**14, 10_000) and base not in used,
                    "overlapping or invalid seed block",
                )
                used.add(base)
            if source == path or name in CALIBRATION:
                result[name] = (int(left), int(right))
    return result


def fixed():
    verify(GUARD / "picks.sha256", GUARD)
    results = json.loads((GUARD / "picks.json").read_bytes())
    require(len(results) == 6, "incomplete controls")
    winners = {}
    for task in TASKS:
        for end in BUDGETS:
            row = results[scope(task, "huber", end)]
            require(
                set(row) == {"fixed", "ema_swa"}
                and all(v in FIXED for v in row.values()),
                "unsupported fixed choice",
            )
            winners[task, end] = row
    return winners


def anchors():
    winners = fixed()
    return [
        [FIXED.index(winners[task, end]["fixed"]) for end in BUDGETS] for task in TASKS
    ]


def prior_hashes(folder, retrained=False):
    """Only calibration data are dependencies. Do not open the old blind observations."""
    expected = {
        row.split("  ")[1]: row.split("  ")[0]
        for row in (GUARD / "records.sha256").read_text().splitlines()
    }
    used = {}
    for name in CALIBRATION:
        for suffix in (".jsonl.xz", ".json"):
            key = name + suffix
            used[key] = digest(folder / key)
            require(
                retrained or expected[key] == used[key],
                f"unexpected calibration source {key}",
            )
    return used


def prior(folder, name):
    require(name in CALIBRATION, "only calibration fits may be reused")
    with lzma.open(folder / f"{name}.jsonl.xz") as stream:
        for _ in range(CALIBRATION[name] // 2):
            pair = [json.loads(stream.readline()) for _ in TASKS]
            for side in (0, 1):
                yield [(data["inputs"][side], data["runs"][side]) for data in pair]
        require(not stream.read(1), "extra calibration fits")


def forecasts(previous):
    return [
        [
            [window["averages"][method]["q"] for method in FIXED]
            for window in run["windows"]
        ]
        for _, run in previous
    ]


def identity(row, task, replay, initial, calibration):
    expected = {
        "seed": replay,
        "steps": 1536,
        "batch": TASKS[task],
        "task": task,
        "hidden": 127,
        "engine": "schedule",
        "method": "double",
        "sync": 28,
        "gamma": 0.95,
        "rate": 0.004,
        "boundary": "fit",
        "inference": "resident",
    }
    require(
        set(row) == {"spec", "initial", "legal", "windows"}
        and row["spec"] == expected
        and row["initial"] == initial,
        "wrong trajectory",
    )
    for window, end in zip(row["windows"], BUDGETS, strict=True):
        columns = {"end", "selected", "comparison", "cells", "estimates", "tabular"}
        if not calibration:
            columns.add("predictions")
        require(window["end"] == end and set(window) == columns, "wrong readout")


def validate_sources():
    for file in ("collector", "analysis"):
        for root in (STREAM, GUARD):
            verify(root / f"{file}.sha256", root)
    verify(DIR / "collector.sha256", DIR)


def panel(folder, name, bases):
    replay, initial = bases[name]
    with lzma.open(folder / f"{name}.jsonl.xz") as stream:
        for i in range(1, PANELS[name] + 1):
            line = stream.readline()
            require(line.endswith(b"\n"), f"missing {name} seed {i}")
            rows = json.loads(line)
            for task, row in zip(TASKS, rows, strict=True):
                identity(row, task, replay + i, initial + i, name in CALIBRATION)
            yield rows
        require(not stream.read(1), "unexpected rows")


def write_new(path, content):
    with path.open("xb") as out:
        out.write(canonical(content))
