"""Audit old Draw16 proposals against the menu, fitted optimum and a new search."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

from check import EPS, HERE, TASKS, TEST, check_csv, mean_se, records

HEADER = (
    "draw_attr,block,task,stream,offset,seed,radius,menu,prefix,full,visited,prefix_rows,"
    "rows,true_prefix,true_full,true_visited,true_prefix_rows,true_rows,truth,model,forecast,..."
)
INDEX = (
    "block,task,stream,offset,optimal,menu,menu_best,model_best,prefix,full,"
    "true_prefix,true_full,menu_regret,extra,true_extra"
)
COVERAGE = (
    "roots,both,prefix_only,full_only,excluded,retained_missed,unvisited,"
    "true_unvisited,prefix_rows,rows,true_prefix_rows,true_rows,"
    "excluded_loss,inside_loss,corrected_loss"
)
ALIGNMENT = (
    "roots,extra,forecast_conflict,forecast_loss,model_conflict,conflict_loss,"
    "conflict_hit,conflict_hit_loss,compatible_hit,compatible_hit_loss,"
    "fitted_floor,search_residual"
)
GROUPS = ("singleton", "agreement", "changed")


class Play(NamedTuple):
    prefix: int
    full: int
    visited: int
    prefix_rows: int
    rows: int


def bits(slots):
    return sum(1 << i for i in set(slots))


def top(row, slots):
    best = max(row[i] for i in slots)
    return best, {i for i in slots if best - row[i] <= EPS}


def audit(menu, truth, model, forecast, old, new):
    maximum, optimal = top(truth, range(len(truth)))
    kept, menu_best = top(truth, menu)
    _, model_best = top(model, menu)
    _, forecast_best = top(forecast, menu)
    p, f = old.prefix, old.full
    a, b = new.prefix, new.full
    pair = {p, f}
    outside = maximum - kept
    extra = kept - max(truth[p], truth[f])
    corrected = kept - max(truth[a], truth[b])
    assert min(outside, extra, corrected) >= 0
    # The most favorable tie among fitted winners gives a lower bound for
    # an exact fitted-model optimizer. A finite search can beat that bound.
    floor = kept - max(truth[i] for i in model_best)
    conflict = not menu_best.intersection(model_best)
    prior = not menu_best.intersection(forecast_best)
    hit = bool(model_best.intersection(pair))
    missing = not optimal.intersection(menu)
    assert missing == (outside > EPS)
    assert conflict == (floor > EPS)
    coverage = {
        "roots": 1,
        "both": int(p in optimal and f in optimal),
        "prefix_only": int(p in optimal and f not in optimal),
        "full_only": int(p not in optimal and f in optimal),
        "excluded": int(missing),
        "retained_missed": int(not missing and not pair.intersection(optimal)),
        "unvisited": len(menu) - old.visited.bit_count() if len(menu) > 1 else 0,
        "true_unvisited": len(menu) - new.visited.bit_count() if len(menu) > 1 else 0,
        "prefix_rows": old.prefix_rows,
        "rows": old.rows,
        "true_prefix_rows": new.prefix_rows,
        "true_rows": new.rows,
        "excluded_loss": outside,
        "inside_loss": extra,
        "corrected_loss": outside + corrected,
    }
    assert sum(coverage[k] for k in COVERAGE.split(",")[1:6]) == 1
    # Split only positive within-menu deficits for the overlap counts.
    # The signed identity uses every root, including successful searches.
    gap = extra > EPS
    alignment = {
        "roots": int(gap),
        "extra": extra,
        "forecast_conflict": int(gap and prior),
        "forecast_loss": extra if prior else 0.0,
        "model_conflict": int(gap and conflict),
        "conflict_loss": extra if conflict else 0.0,
        "conflict_hit": int(gap and conflict and hit),
        "conflict_hit_loss": extra if conflict and hit else 0.0,
        "compatible_hit": int(gap and not conflict and hit),
        "compatible_hit_loss": extra if not conflict and hit else 0.0,
        "fitted_floor": floor,
        "search_residual": extra - floor,
    }
    delta = {
        "prefix": truth[p] - truth[a],
        "full": truth[f] - truth[b],
        "pair": corrected - extra,
    }
    case = None
    if not {p, f, a, b}.issubset(optimal):
        case = [
            bits(optimal),
            bits(menu),
            bits(menu_best),
            bits(model_best),
            p,
            f,
            a,
            b,
            outside,
            extra,
            corrected,
        ]
    return coverage, alignment, delta, case


def parse(key, row, archive):
    block, task, stream, offset = key
    seed = 0x6472_6177_0000_0000 + (
        block * 10_000_000
        + TASKS.index(task) * 1_000_000
        + stream * 4096
        + 1024
        + offset
    )
    assert row[:6] == list(map(str, ("draw_attr", *key, seed)))
    radius, mask = float(row[6]), int(row[7])
    assert 0 <= radius < math.inf
    old = Play(*map(int, row[8:13]))
    new = Play(*map(int, row[13:18]))
    scores = list(map(float, row[18:]))
    assert all(map(math.isfinite, scores))
    assert len(scores) == 3 * (8 if task == "Contracts" else 4)
    truth, model, forecast = scores[::3], scores[1::3], scores[2::3]
    menu = {i for i, q in enumerate(forecast) if max(forecast) - q <= radius}
    assert bits(menu) == mask
    live = len(menu) > 1
    for play in (old, new):
        assert {play.prefix, play.full} <= menu
        assert live <= play.prefix_rows <= 8 * live
        assert play.prefix_rows <= play.rows <= play.prefix_rows + 120 * live
        assert not play.visited & ~mask
        if live:
            pair = bits([play.prefix, play.full])
            assert play.visited & pair == pair
        else:
            assert play.visited == 0

    earlier = next(archive)
    assert earlier[:5] == list(map(str, ("draw_root", *key)))
    assert int(earlier[6]) == seed
    p, f = old.prefix, old.full
    assert tuple(map(int, earlier[8:15])) == (
        len(menu),
        8 * live,
        old.prefix_rows,
        128 * live,
        old.rows,
        p,
        f,
    )
    assert tuple(map(float, earlier[16:])) == tuple(
        max(truth) - truth[i] for i in (p, f)
    )
    if p != f:
        for action in (p, f):
            assert next(archive)[:7] == list(map(str, ("draw_law", *key, action, 16)))
    group = "singleton" if not live else "agreement" if p == f else "changed"
    return radius, group, menu, truth, model, forecast, old, new


def panel(block, task, rows, archive, tables):
    coverage = defaultdict(Counter)
    alignment = defaultdict(Counter)
    differences = defaultdict(list)
    for stream in range(32):
        radii = set()
        for offset in range(TEST):
            key = block, task, stream, offset
            radius, group, menu, *data = parse(key, next(rows), archive)
            radii.add(radius)
            cover, align, delta, case = audit(menu, *data)
            for row in (("all", 0), (group, 0), (group, len(menu))):
                coverage[row].update(cover)
            for name in ("all", group):
                alignment[name].update(align)
            for name, value in delta.items():
                differences[name].append(value)
            if case:
                tables["attribution-cases"].append([*key, *case])
        assert len(radii) == 1

    for (group, width), counts in sorted(coverage.items()):
        tables["coverage"].append(
            [
                block,
                task,
                group,
                width or "all",
                *(counts[k] for k in COVERAGE.split(",")),
            ]
        )
    for group in ("all", *GROUPS):
        counts = alignment[group]
        assert math.isclose(
            counts["extra"],
            counts["fitted_floor"] + counts["search_residual"],
            abs_tol=1e-10,
        )
        tables["alignment"].append(
            [block, task, group, *(counts[k] for k in ALIGNMENT.split(","))]
        )
    for name, data in differences.items():
        fits = [math.fsum(data[i : i + TEST]) / TEST for i in range(0, len(data), TEST)]
        maximum = max(data)
        s, i = divmod(data.index(maximum), TEST)
        tables["dynamics"].append(
            [
                block,
                task,
                name,
                *mean_se(fits),
                sum(d < -EPS for d in data),
                sum(d > EPS for d in data),
                math.fsum(d for d in data if d < 0),
                math.fsum(d for d in data if d > 0),
                max(maximum, 0),
                f"{s}/{i}" if maximum > 0 else "",
            ]
        )
    return coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("attribution", type=Path)
    parser.add_argument("--write-index", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("checks require Python without -O")
    archive, rows = records(args.original), records(args.attribution, HEADER, None)
    tables = {
        "coverage": [["block", "task", "group", "width", *COVERAGE.split(",")]],
        "alignment": [["block", "task", "group", *ALIGNMENT.split(",")]],
        "dynamics": [
            [
                "block",
                "task",
                "action",
                "mean",
                "se",
                "wins",
                "losses",
                "negative",
                "positive",
                "worst",
                "case",
            ]
        ],
        "attribution-cases": [INDEX.split(",")],
    }
    with (HERE / "restriction.csv").open(encoding="utf-8") as original:
        previous = csv.DictReader(original)
        for block in range(2):
            for task in TASKS:
                cover = panel(block, task, rows, archive, tables)
                for group in GROUPS:
                    stored = next(previous)
                    counts = cover[group, 0]
                    assert (int(stored["block"]), stored["task"], stored["group"]) == (
                        block,
                        task,
                        group,
                    )
                    assert int(stored["roots"]) == counts["roots"]
                    assert (
                        int(stored["losses"])
                        == counts["excluded"] + counts["retained_missed"]
                    )
                    pair = (counts["excluded_loss"] + counts["inside_loss"]) / (
                        32 * TEST
                    )
                    assert math.isclose(
                        float(stored["contribution"]), pair, abs_tol=1e-12
                    )
        assert next(previous, None) is None
    assert next(rows, None) is None and next(archive, None) is None
    for name, table in tables.items():
        check_csv(name, table, args.write_index)


if __name__ == "__main__":
    main()
