"""Recover disjoint odd and even sweeps of the same development history."""

import sys
from collections import Counter
from itertools import islice
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "menu"))

import design as d
import evidence
import trajectory as t
from records import BUDGETS, FIXED, digest, require, verify

N = 32
PANELS = {"steady": "development", "late": "late_development"}


class Sample(NamedTuple):
    policies: dict
    counts: list
    halves: tuple


def half(menus, cells, steps):
    order = []
    kernel = []
    for menu, row in zip(menus, cells, strict=True):
        require(
            sum(cell.total() for cell in row) == (steps if menu else 0), "wrong split"
        )
        active = [a for a in menu if row[a]]
        order.append(active)
        branches = []
        for a in active:
            events = [(*event, n) for event, n in row[a].items()]
            branches.append(
                evidence.empirical.reconstruct(events, menus, row[a].total())
            )
        kernel.append(tuple(branches))
    values = evidence.empirical.plan(tuple(kernel))
    return [
        dict(zip(m, q, strict=True)) for m, q in zip(order, values, strict=True) if m
    ]


def windows(task, item):
    info = item["info"]
    menus = info["legal"]
    live = [s for s, m in enumerate(menus) if m]
    history = t.History(menus)
    odd = [[Counter() for _ in m] for m in menus]
    _, forecasts = t.decode(info, item["arms"][0])
    result = {}
    samples = t.sampled(task, info["spec"]["seed"], menus, item["late"])
    for i, batch in enumerate(samples, 1):
        history.add(batch)
        if i % 2:
            for s, a, event in batch:
                odd[s][a][event] += 1
        if i in BUDGETS:
            even = [
                [total - sub for total, sub in zip(counts, part, strict=True)]
                for counts, part in zip(history.cells, odd, strict=True)
            ]
            halves = tuple(half(menus, h, i // 2) for h in (odd, even))
            counts = [tuple(history.hits[s]) for s in live]
            order = [menus[s] for s in live]
            controls = {
                name: evidence.actions(forecasts[i][name], order, counts, 1)
                for name in FIXED
            }
            controls.update(history.plans(menus, item["plans"][BUDGETS.index(i)]))
            result[i] = Sample(controls, counts, halves)
    require(history.check.hexdigest() == item["proof"], "wrong common samples")
    return result


def check(folder):
    require(folder.is_dir() and not folder.is_symlink(), "missing menu records")
    hashes = {
        name: h
        for h, name in (
            row.split("  ")
            for row in (d.HERE / "calibration.sha256").read_text().splitlines()
        )
    }
    for label in PANELS.values():
        name = label + ".jsonl.xz"
        require(digest(folder / name) == hashes[name], "different development archive")


def read(folder):
    check(folder)
    verify(d.HERE / "source.sha256", d.HERE)
    bases = d.seeds(d.HERE / "seeds.tsv")
    for logger, panel in PANELS.items():
        groups = {(task, n): [] for task in d.c.TASKS for n in BUDGETS}
        for pair in islice(d.records(folder, panel, bases), N):
            for task, row in zip(d.c.TASKS, pair, strict=True):
                for n, sample in windows(task, row).items():
                    groups[task, n].append(sample)
        for key, rows in groups.items():
            require(len(rows) == N, "incomplete development sample")
            yield logger, key, rows
    check(folder)
