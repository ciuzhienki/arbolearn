"""Verify recorded searches against the frozen anchors and independently generated inputs."""

import csv
import gzip
import math
import struct
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit
from oracle import WORD, Root, Stream, roots, standardized
from plan import BUDGETS, DRAWS, require
from run import HERE, jobs

MEAN = "mean-track-16-0"
EXTRA = (MEAN, "adaptive", "progressive", "uncertain", "stop")


@cache
def controls():
    with (HERE / "anchors.tsv").open() as stream:
        return {
            (row["task"], int(row["B"])): (row["anchor"], row["tuned"])
            for row in csv.DictReader(stream, delimiter="\t")
        }


def domain(task):
    return "lake" if task == "lake8" else task


def schedules(task, seed):
    work = []
    for budget in BUDGETS:
        anchor, tuned = controls()[domain(task), budget]
        work.extend((level, anchor) for level in (budget // 2, budget, 2 * budget))
        work.extend((budget, name) for name in (tuned, *EXTRA))
    result = list(dict.fromkeys(work))
    Stream(WORD ^ seed).shuffle(result)
    return result


def top(root, seed):
    avg = tuple((a + b) / 2 for a, b in zip(root.q, root.r))
    z = standardized(avg)
    peak = math.exp(max(z))
    tied = [
        i
        for i, value in enumerate(z)
        if struct.unpack("f", struct.pack("f", math.exp(value) / peak))[0] == 1
    ]
    sampler = Stream(seed)
    while True:
        slot, low = divmod(sampler.next() * len(tied), 2**64)
        if low >= 2**64 % len(tied):
            return tied[slot], tied[0], len(tied)


@dataclass
class Pool:
    task: str
    number: int
    inputs: list
    arms: dict
    elapsed: dict
    plans: dict
    fit: int
    ties: int


def pool(lines, task, index, seed, planned):
    def fields(label):
        line = next(lines)
        require(line.endswith("\n"), "truncated record")
        row = line.rstrip("\n").split("\t")
        require(row[0] == label, f"missing {label} in {task} {index}")
        return row

    _, recorded_task, number, saved_seed, ns, draws = fields("P")
    require(
        (recorded_task, int(number), int(saved_seed), int(draws))
        == (task, index, seed, DRAWS[task]),
        "bad pool header",
    )
    require(int(ns) > 0, "invalid fit time")
    ref = list(roots(task, seed))
    inputs = [Root.read(fields("R"), item) for item in ref]
    for root in inputs:
        root.order = root.mean
    plans = {}
    if planned:
        for budget in BUDGETS:
            row = fields("L")
            require(int(row[1]) == budget, "wrong assignment budget")
            plans[budget] = row[2:]
    arms, elapsed = {"zero": [], "first": []}, {"zero": []}
    ties = 0
    for root, (_, search_seed, _) in zip(inputs, ref, strict=True):
        _, time_ns, chosen, first, count = fields("Z")
        require(
            (int(chosen), int(first), int(count)) == top(root, search_seed),
            "zero-budget tie mismatch",
        )
        ties += int(count) > 1
        for label, action in (("zero", chosen), ("first", first)):
            arms[label].append(audit.Decision(int(action), 0, 0, 0, 0, 0, None))
        require(int(time_ns) > 0, "invalid initial time")
        elapsed["zero"].append(int(time_ns))
    for level, method in schedules(task, seed):
        decisions, times = [], []
        for root in inputs:
            _, visits, name, raw_ns, result = fields("D")
            require(
                (int(visits), name) == (level, method) and int(raw_ns) > 0,
                "wrong fixed schedule",
            )
            decisions.append(
                audit.decision(
                    result, method, level, root, task in {"contracts", "stock"}
                )
            )
            times.append(int(raw_ns))
        arms[level, method] = decisions
        elapsed[level, method] = times
    return Pool(task, index, inputs, arms, elapsed, plans, int(ns), ties)


def read(path, seeds, panel):
    with gzip.open(path, "rt", encoding="ascii") as stream:
        for task, index, seed in jobs(seeds, panel):
            yield pool(stream, task, index, seed, panel != "dev")
        require(next(stream, None) is None, "extra records")
