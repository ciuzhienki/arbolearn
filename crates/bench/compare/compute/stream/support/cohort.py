"""Experiment layout, seed separation, and worker input identities."""

import json
import lzma
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STREAM = HERE.parent
ROOT = HERE.parents[5]
sys.path[1:1] = [str(STREAM), str(STREAM / "choice")]

from records import BUDGETS, FIXED, canonical, dates, digest, require, verify

TASKS = {"lake": 11, "inventory": 13}
CALIBRATION = {"development": 96, "validation": 96}
BLIND = {"a": 512, "b": 512}
PANELS = CALIBRATION | BLIND
DATES = sorted({t for end in BUDGETS for t in dates(end)})
COUNTS = (1, 2, 4, 8)
MODELS = (*FIXED, *(f"read{j}" for j in range(1, 10)))
UNIT = 10**15
TOL = 1e-10


def code_lock():
    verify(HERE / "source.sha256", HERE)
    verify(HERE / "rust.sha256", ROOT)
    return digest(HERE / "source.sha256")


def seeds(path):
    require(
        (HERE / "commitment.sha256").read_text() == f"{digest(path)}  seeds.tsv\n",
        "uncommitted seeds",
    )
    occupied = set()
    for older in (STREAM, STREAM / "guard", STREAM / "choice"):
        verify(older / "commitment.sha256", older)
        for line in (older / "seeds.tsv").read_text().splitlines():
            occupied.update(map(int, line.split()[1:3]))
    result = {}
    for text, (name, n) in zip(
        path.read_text().splitlines(), PANELS.items(), strict=True
    ):
        label, first, second, count = text.split("\t")
        require((label, int(count)) == (name, n), "wrong panel")
        pair = int(first), int(second)
        for seed in pair:
            require(
                seed in range(10**14, 9 * 10**14, 10_000) and seed not in occupied,
                "seed block collision",
            )
            occupied.add(seed)
        result[name] = pair
    used = set()
    for name, (replay, model) in result.items():
        for offset in range(1, PANELS[name] + 1):
            for task in TASKS:
                r, m = shifted(task, replay + offset, model + offset)
                for value in (r, m, r + UNIT, r + 2 * UNIT, r + 3 * UNIT):
                    require(value < 2**64 and value not in used, "overlapping stream")
                    used.add(value)
    return result


def shifted(task, replay, initial):
    increment = 10 * UNIT if task == "inventory" else 0
    return replay + increment, initial + increment


def identity(row, task, replay, initial):
    seed, model = shifted(task, replay, initial)
    expected = {
        "seed": seed,
        "task": task,
        "steps": max(BUDGETS),
        "batch": TASKS[task],
        "hidden": 127,
        "sync": 28,
        "gamma": 0.95,
        "rate": 0.004,
        "engine": "schedule",
        "method": "double",
        "boundary": "fit",
        "inference": "resident",
    }
    info = row["info"]
    require(
        set(row) == {"info", "windows", "reads"}
        and set(info) == {"spec", "parameters", "initial", "legal"}
        and type(info["spec"]["seed"]) is int
        and type(info["initial"]) is int
        and info["spec"] == expected
        and info["initial"] == model,
        "wrong trajectory",
    )
    require([item[0] for item in row["reads"]] == DATES, "wrong export dates")
    require(tuple(w["end"] for w in row["windows"]) == BUDGETS, "missing prefix")


def read(folder, name, bases):
    replay, model = bases[name]
    with lzma.open(folder / f"{name}.jsonl.xz") as stream:
        for index in range(1, PANELS[name] + 1):
            line = stream.readline()
            require(line.endswith(b"\n"), f"short panel {name}")
            data = json.loads(line)
            for task, trajectory in zip(TASKS, data, strict=True):
                identity(trajectory, task, replay + index, model + index)
            yield data
        require(not stream.read(1), "extra trajectories")


def write(folder, name, value):
    with (folder / name).open("xb") as target:
        target.write(canonical(value))


def choices(data=None):
    if data is None:
        return [[0] * len(BUDGETS) for _ in TASKS]
    return [
        [FIXED.index(data[f"{task}.{end}"]["fixed"]) for end in BUDGETS]
        for task in TASKS
    ]
