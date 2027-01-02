# usage: python3 -BS development.py NEW_RECORDS_DIR
"""Collect the calibration, commit the winner, then collect development and a possible correction."""

import hashlib
import json
import lzma
import sys
from collections import defaultdict
from fractions import Fraction as Q
from pathlib import Path
from random import Random
from statistics import mean, variance
from time import perf_counter_ns, process_time_ns
from typing import NamedTuple

from particles import Record, sample
from simulator import simulator

HERE = Path(__file__).resolve().parent
RUNTIME = {"development.py", "particles.py", "simulator.py"}
INPUTS = RUNTIME | {
    "analysis.md",
    "bounds.md",
    "protocol.md",
    "review.py",
    "moments.py",
    "test_twisting.py",
}
WIDTHS = (32, 128)
RETENTION = (220, 224, 228, 232)
ACCURACY = (240, 128, 16)
QUOTAS = ("Half", "Quarter", "Three")
GUIDES = ("Late", "Middle", "Guided")
REPEATS = {"tune": 128, "develop": 256, "correct": 256}


class Run(NamedTuple):
    width: int
    retention: int
    accuracy: int
    repetition: int
    method: str


class Observation(NamedTuple):
    record: Record
    accept: bool
    normalized_accept: bool
    cpu_ns: int


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(full=False):
    manifest = HERE / "inputs.sha256"
    lines = manifest.read_text(encoding="ascii").splitlines()
    entries = {name: key for key, name in (line.split() for line in lines)}
    check(len(lines) == len(INPUTS) and entries.keys() == INPUTS, "input inventory")
    for name in INPUTS if full else RUNTIME:
        check(digest(HERE / name) == entries[name], "frozen input: " + name)
    return digest(manifest)


def jobs(stage, winner=None):
    methods = {
        "tune": ("Direct", *QUOTAS, *GUIDES),
        "develop": ("Direct", "Flat", *GUIDES, winner),
        "correct": ("Shrink",),
    }[stage]
    if stage == "develop":
        check(winner in QUOTAS, "fixed quota")
    for width in WIDTHS:
        for s in RETENTION:
            for a in ACCURACY[:1] if stage == "tune" else ACCURACY:
                for j in range(REPEATS[stage]):
                    k = j % len(methods)
                    for name in methods[k:] + methods[:k]:
                        yield Run(width, s, a, j, name)


def seed(stage, run, stream):
    phase = "tune" if stage == "tune" else "develop"
    label = "/".join(map(str, ("twist-dev-v1", phase, *run[:4], stream)))
    return int.from_bytes(hashlib.sha256(label.encode("ascii")).digest(), "big")


def perform(stage, run):
    begin = process_time_ns()
    advance = simulator(
        run.width, run.retention, run.accuracy, seed(stage, run, "world")
    )
    draws = Random(seed(stage, run, run.method)).getrandbits
    record = sample(run.width, run.method, advance, draws)
    accept = 64 * record.failed_mass < record.denominator
    normalized = 64 * record.failed_mass < record.total_mass
    return Observation(record, accept, normalized, process_time_ns() - begin)


def collect(root, stage, winner=None):
    table = {}
    start = process_time_ns(), perf_counter_ns()
    with lzma.open(
        root / (stage + ".jsonl.xz"), "xt", encoding="ascii", preset=1
    ) as out:
        for run in jobs(stage, winner):
            obs = perform(stage, run)
            table[run] = obs
            print(json.dumps([run, *obs], separators=(",", ":")), file=out)
    clock = {
        "process_ns": process_time_ns() - start[0],
        "wall_ns": perf_counter_ns() - start[1],
        "plans_ns": sum(x.cpu_ns for x in table.values()),
        "plans": len(table),
    }
    return table, clock


def spread(table, method, accuracy):
    values = defaultdict(list)
    for run, obs in table.items():
        if run.method == method and run.accuracy == accuracy:
            row = obs.record
            values[run.width, run.retention].append(Q(row.failed_mass, row.denominator))
    return {key: variance(points) for key, points in values.items()}


def relative(data, base, repeats):
    # The floor is the sample variance if one Direct path failed across all repeats.
    return mean(
        v / max(base[n, s], Q(1, repeats * n * n)) for (n, s), v in data.items()
    )


def tune(table):
    base = spread(table, "Direct", ACCURACY[0])
    values = {
        name: relative(spread(table, name, ACCURACY[0]), base, REPEATS["tune"])
        for name in (*QUOTAS, *GUIDES)
    }
    return {
        "winner": min(QUOTAS, key=values.get),
        "schedule": min(GUIDES, key=values.get),
        "relative_variance": {name: str(v) for name, v in values.items()},
        "zero_cells": sum(v == 0 for v in base.values()),
    }


def correction(table):
    ratios, zeros = [], []
    for a in ACCURACY:
        base = spread(table, "Direct", a)
        ratios.append(relative(spread(table, "Guided", a), base, REPEATS["develop"]))
        zeros.append(sum(v == 0 for v in base.values()))
    match, _, reverse = ratios
    enabled = bool(zeros[0] or zeros[-1] or match >= 1 or reverse > 2)
    return {
        "enabled": enabled,
        "variance_ratios": [str(r) for r in ratios],
        "zero_cells": zeros,
    }


def stamp(root, stage, info):
    return {
        "stage": stage,
        "sha256": digest(root / (stage + ".jsonl.xz")),
        "inputs": verify(),
        **info,
    }


def save(root, name, data):
    with (root / name).open("x", encoding="ascii") as f:
        print(json.dumps(data, sort_keys=True, indent=2), file=f)


def main(args):
    if len(args) != 1 or args[0].startswith("-"):
        raise SystemExit("usage: python3 -BS development.py NEW_RECORDS_DIR")
    verify()
    root = Path(args[0])
    root.mkdir()
    clocks = {}
    info = {}
    for stage, decision in (("tune", tune), ("develop", correction)):
        winner = None if stage == "tune" else info["winner"]
        table, clock = collect(root, stage, winner)
        start = process_time_ns()
        info = decision(table)
        clock["selection_ns"] = process_time_ns() - start
        clocks[stage] = clock
        save(root, stage + ".json", stamp(root, stage, info))
        if stage == "tune":
            check(
                json.loads((root / "tune.json").read_bytes())
                == stamp(root, stage, info),
                "lock",
            )
    if info["enabled"]:
        _, clocks["correct"] = collect(root, "correct")
        save(root, "correct.json", stamp(root, "correct", {}))
    save(root, "clock.json", clocks)


if __name__ == "__main__":
    main(sys.argv[1:])
