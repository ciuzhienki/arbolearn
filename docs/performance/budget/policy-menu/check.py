"""Check both policy menu panels and report paired comparisons in return units."""

# usage: python3 -BS check.py [--log PATH] [--reference PATH] [--report contrasts|losses|overlap|samples]

import argparse
import csv
import math
import statistics
import sys
from itertools import product
from pathlib import Path
from typing import NamedTuple

PANELS = (7305100, 7315100)
TASKS = ("Lake", "Cliff", "Contracts")
HORIZONS = (8, 128)
MODELS = ("fit", "independent", "oracle")
SIZE = 16
TOL = 1e-9
FIELDS = [
    "task",
    "seed",
    "horizon",
    "model",
    "short",
    "long",
    "menu",
    "union",
    "guard",
    "direct",
    "restricted_states",
]


class Scores(NamedTuple):
    short: float
    long: float
    menu: float
    union: float
    guard: float
    direct: float
    restricted_states: int


def keys():
    for panel, task in product(PANELS, TASKS):
        for seed, model, horizon in product(
            range(panel, panel + SIZE), MODELS, HORIZONS
        ):
            yield task, seed, horizon, model


def records(stream, rust):
    if rust:
        # With one test thread the first record can follow the test name.
        for line in stream:
            if "test result: FAILED" in line:
                raise ValueError("the Rust test reported failure")
            _, marker, tail = line.partition("menu,")
            if marker:
                yield tail.strip().split(",")
    else:
        reader = csv.reader(stream)
        if next(reader, None) != FIELDS:
            raise ValueError("unexpected sample header")
        yield from reader


def read(path, *, rust=False, reference=False):
    result = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in records(stream, rust):
            if len(row) != (9 if reference else len(FIELDS)):
                raise ValueError(f"wrong column count in {row}")
            task, seed, horizon, model, *tail = row
            key = task, int(seed), int(horizon), model
            if key in result:
                raise ValueError(f"duplicate sample {key}")
            scores = tuple(map(float, tail if reference else tail[:-1]))
            if not all(map(math.isfinite, scores)):
                raise ValueError(f"nonfinite return in {key}")
            result[key] = scores if reference else Scores(*scores, int(tail[-1]))
    difference = set(keys()).symmetric_difference(result)
    if difference:
        raise ValueError(f"missing or extra key {min(difference)}")
    return result


def validate(rows):
    for key, values in rows.items():
        task, seed, horizon, model = key
        oracle = rows[task, seed, horizon, "oracle"]
        if values[:2] != oracle[:2]:
            raise ValueError(f"the model changed a frozen policy score at {key}")
        if values.restricted_states != 0 or values.union != values.direct:
            raise ValueError(f"full support control failed at {key}")
        if (
            values.menu > oracle.menu + TOL
            or max(values.direct, values.guard) > oracle.direct + TOL
        ):
            raise ValueError(f"oracle ceiling failed at {key}")
        if model == "oracle" and (
            values.menu + TOL < max(values.short, values.long)
            or values.guard + TOL < values.short
            or values.direct + TOL < max(values.menu, values.guard)
        ):
            raise ValueError(f"oracle ordering failed at {key}")


def compare(rows, replay, label):
    errors = []
    changed = [0] * len(next(iter(replay.values())))
    for key in keys():
        for i, (a, b) in enumerate(zip(rows[key], replay[key])):
            if a != b:
                changed[i] += 1
            errors.append((abs(a - b), key, FIELDS[4 + i]))
    worst = max(errors)
    if worst[0] > TOL:
        raise ValueError(f"{label} differs by {worst}")
    print(
        f"{label} changed counts {changed}, largest absolute gap {worst[0]:.6g}",
        file=sys.stderr,
    )


def comparisons(scores, model):
    # The two frozen policies are identical across models. Count that contrast once.
    if model == "fit":
        yield "frozen", "long", "short", scores.long, scores.short
    for candidate in ("menu", "guard", "direct"):
        for baseline in ("short", "long"):
            yield (
                model,
                candidate,
                baseline,
                getattr(scores, candidate),
                getattr(scores, baseline),
            )
    yield model, "menu", "guard", scores.menu, scores.guard
    yield model, "menu", "direct", scores.menu, scores.direct
    yield model, "menu", "better_fixed", scores.menu, max(scores.short, scores.long)


def contrasts(rows, writer, losses):
    header = "task panel horizon model candidate baseline"
    if losses:
        writer.writerow(
            (header + " seed candidate_return baseline_return delta").split()
        )
    else:
        writer.writerow(
            (
                header
                + " mean_candidate mean_baseline mean_delta paired_se relative_pct"
                " wins losses unresolved worst_seed worst_delta best_seed best_delta"
            ).split()
        )
    for task, panel, horizon, model in product(TASKS, PANELS, HORIZONS, MODELS):
        grouped = {}
        for seed in range(panel, panel + SIZE):
            scores = rows[task, seed, horizon, model]
            for law, candidate, baseline, a, b in comparisons(scores, model):
                key = (task, panel, horizon, law, candidate, baseline)
                if losses:
                    if a - b < -TOL:
                        writer.writerow((*key, seed, a, b, a - b))
                else:
                    grouped.setdefault(key, []).append((seed, a, b))
        for key, group in grouped.items():
            deltas = [a - b for _, a, b in group]
            diff = statistics.fmean(deltas)
            old = statistics.fmean(b for _, _, b in group)
            new = statistics.fmean(a for _, a, _ in group)
            wins = sum(d > TOL for d in deltas)
            lost = sum(d < -TOL for d in deltas)
            worst = min(deltas)
            best = max(deltas)
            writer.writerow(
                (
                    *key,
                    new,
                    old,
                    diff,
                    statistics.stdev(deltas) / math.sqrt(SIZE),
                    100 * diff / abs(old) if old else "",
                    wins,
                    lost,
                    SIZE - wins - lost,
                    panel + deltas.index(worst),
                    worst,
                    panel + deltas.index(best),
                    best,
                )
            )


def overlap(rows, writer):
    writer.writerow(
        [
            "task",
            "panel",
            "horizon",
            "fit_gap",
            "independent_gap",
            "both",
            "fit_only",
            "independent_only",
            "neither",
        ]
    )
    for task, panel, horizon in product(TASKS, PANELS, HORIZONS):
        gaps = []
        for seed in range(panel, panel + SIZE):
            fit, held, oracle = (rows[task, seed, horizon, law].menu for law in MODELS)
            gaps.append((oracle - fit, oracle - held))
        pairs = [(a > TOL, b > TOL) for a, b in gaps]
        writer.writerow(
            (
                task,
                panel,
                horizon,
                *map(statistics.fmean, zip(*gaps)),
                *(pairs.count(kind) for kind in product((True, False), repeat=2)),
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log", type=Path, help="check a new Rust run against the archive"
    )
    parser.add_argument(
        "--reference", type=Path, help="compare the five original return columns"
    )
    parser.add_argument(
        "--report",
        choices=("contrasts", "losses", "overlap", "samples"),
        default="contrasts",
    )
    args = parser.parse_args()
    rows = read(Path(__file__).with_name("samples.csv"))
    validate(rows)
    if args.log:
        replay = read(args.log, rust=True)
        validate(replay)
        compare(rows, replay, "Rust")
        rows = replay
    if args.reference:
        compare(rows, read(args.reference, rust=True, reference=True), "Reference")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.report == "samples":
        writer.writerow(FIELDS)
        for key in keys():
            writer.writerow((*key, *rows[key]))
    elif args.report == "overlap":
        overlap(rows, writer)
    else:
        contrasts(rows, writer, args.report == "losses")


if __name__ == "__main__":
    main()
