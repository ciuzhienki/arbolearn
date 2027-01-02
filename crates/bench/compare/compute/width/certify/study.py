"""Rebuild the fixed development summary using only public task definitions."""
# usage: python3 -BS study.py [--check]

import argparse
import runpy
from collections import defaultdict
from copy import copy
from dataclasses import astuple, replace
from functools import cache
from pathlib import Path
from typing import NamedTuple

from models import Jobs, Stations
from planner import Work, decide, frontier, hindsight

HERE = Path(__file__).resolve().parent
JOBS = runpy.run_path(str(HERE.parent / "divisor/schedule.py"))
MAPS = runpy.run_path(str(HERE.parents[1] / "parallel/waves/oracle.py"))
ORDINARY = {"Ordinary", "Rival"}
SHARED = {"Owner", "Other"}


class Result(NamedTuple):
    work: Work
    changed: int
    regret: int


def experiment(make, reference, depths):
    full = make()
    expected = full.full()
    optimal = min(expected)
    canonical = expected.index(optimal)
    if expected != reference:
        raise ArithmeticError("wrong reference")
    results = {}

    def record(name, model, action, exact):
        regret = expected[action] - optimal
        if exact and action != canonical:
            raise ArithmeticError(f"{name} changed the optimal action")
        results[name] = Result(model.work, int(action != canonical), regret)

    record("Full", full, canonical, True)
    special = make()
    score, winner = special.special()
    if score != optimal:
        raise ArithmeticError("specialized solve failed")
    record("Special", special, winner, True)
    for extra in (False, True):
        direct = make()
        record("One" if extra else "Direct", direct, direct.direct(extra), False)

    floors = {}
    for depth in depths:
        for ordinary in (False, True):
            prepared = make()
            rows = frontier(prepared, depth, ordinary)
            if not ordinary:
                shared_rows = rows
                floors[depth] = hindsight(rows, full.cache)
                if not all(r.low <= full.cache[r.state] <= r.high for r in rows):
                    raise ArithmeticError("bound missed a real continuation")
            elif [r._replace(second=None) for r in rows] != shared_rows:
                raise ArithmeticError("different cut states")
            rules = (
                ("Ordinary", "Rival")
                if ordinary
                else ("Predict", "Value", "Owner", "Other")
            )
            for name in rules:
                # A prepared prefix is immutable. Copy every cache that the paid solver can extend.
                model = copy(prepared)
                model.work = replace(prepared.work)
                model.cache = {}
                if ordinary and any(
                    r.second and r.second[1] == r.first[1] for r in rows
                ):
                    raise ArithmeticError("repeated first action")
                if isinstance(model, Jobs):
                    model.bounds = prepared.bounds.copy()
                else:
                    model.orders = {}
                action = decide(rows, name, model.solve, model.work)
                if name != "Predict" and model.work.calls < floors[depth]:
                    raise ArithmeticError("beat the hindsight minimum")
                record(f"{name}{depth}", model, action, name != "Predict")
    return results, floors


def tag():
    game = MAPS["Game"](4, 0xD6CEFF00)

    @cache
    def value(state):
        if state is None:
            return 0
        return max(g - value(nxt) for g, nxt in game.moves(*state))

    # The deliberately invalid control lets the first player choose the opponent's reply.
    def cooperative(state):
        if state is None:
            return 0
        return min(g - value(nxt) for g, nxt in game.moves(*state))

    results = []
    for (a, b), q in zip(game.pairs, game.q, strict=True):
        options = list(game.moves(0, a, b))
        if tuple(g - value(child) for g, child in options) != q:
            raise ArithmeticError("Tag solve failed")
        plan = [g - cooperative(child) for g, child in options]
        action = plan.index(max(plan))
        results.append(
            Result(Work(), int(action != q.index(max(q))), max(q) - q[action])
        )
    return results


def inputs(family, i):
    if family == "Jobs":
        tasks = JOBS["world"](0xD6CE0000 + i)
        scores = [-x for x in JOBS["_solve"](tasks)]
        return lambda: Jobs(tasks), scores, (2, 4)
    seed = 0xD6CE1000 + i
    state = (137 * i + 29) % 1024
    fares = [MAPS["splitmix"]((seed << 32) | (32 << 24) | j) >> 60 for j in range(256)]
    scores = [-x for x in MAPS["Game"](32, seed).q[state]]
    return lambda: Stations(fares, state), scores, (2, 3)


def summarize(family, group, floors):
    def total(rule, metric):
        return sum(getattr(x.work, metric) for x in group[rule])

    def best(metric, controls):
        return min(controls, key=lambda rule: (total(rule, metric), rule))

    controls = [
        name
        for name, rows in group.items()
        if not any(r.changed for r in rows) and name[:-1] not in SHARED
    ]
    ordinary = [name for name in controls if name[:-1] in ORDINARY]
    metrics = ("candidates", "charged")
    if ordinary:
        references = [best(metric, controls) for metric in metrics]
        fewest = total(best("calls", ordinary), "calls")
    for name, rows in group.items():
        trial = name[:-1] in SHARED
        scores = tuple(total(name, m) for m in metrics)
        comparisons = []
        proceed = trial and total(name, "calls") < fewest
        for j, metric in enumerate(metrics):
            if not trial:
                comparisons.extend(["-", "-", "-"])
                continue
            ref = references[j]
            differences = [
                getattr(x.work, metric) - getattr(y.work, metric)
                for x, y in zip(rows, group[ref], strict=True)
            ]
            comparisons.extend([ref, sum(differences), max(differences)])
            proceed &= sum(differences) < 0
        yield [
            family,
            name,
            len(rows),
            sum(x.changed for x in rows),
            sum(x.regret > 0 for x in rows),
            sum(x.regret for x in rows),
            max(x.regret for x in rows),
            sum(x.work.calls == 0 for x in rows) if name[-1].isdigit() else "-",
            floors[int(name[-1])] if trial else "-",
            *(sum(vals) for vals in zip(*(astuple(x.work) for x in rows), strict=True)),
            *scores,
            *comparisons,
            ("continue" if proceed else "stop") if trial else "-",
        ]


def study():
    fields = [
        "task",
        "rule",
        "cases",
        "changed",
        "losses",
        "regret",
        "worst",
        "no_calls",
        "floor",
        *Work.__annotations__,
        "candidates",
        "charged",
        "control",
        "delta",
        "max_delta",
        "charged_control",
        "charged_delta",
        "max_charged_delta",
        "gate",
    ]
    yield fields
    for family in ("Jobs", "Stations"):
        group = defaultdict(list)
        floors = defaultdict(int)
        for i in range(8):
            result, minimum = experiment(*inputs(family, i))
            for name, row in result.items():
                group[name].append(row)
            for depth, count in minimum.items():
                floors[depth] += count
        yield from summarize(family, group, floors)
    example = tag()
    yield [
        "Tag",
        "Cooperative",
        len(example),
        sum(x.changed for x in example),
        sum(x.regret > 0 for x in example),
        sum(x.regret for x in example),
        max(x.regret for x in example),
        *(["-"] * (len(fields) - 7)),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(usage="python3 -BS study.py [--check]")
    parser.add_argument("--check", action="store_true")
    data = parser.parse_args()
    text = "".join("\t".join(map(str, row)) + "\n" for row in study())
    if data.check:
        if text != (HERE / "screen.tsv").read_text():
            raise SystemExit("development summary differs")
        print("All development summaries match.")
    else:
        print(text, end="")
