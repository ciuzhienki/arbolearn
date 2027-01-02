"""Measure where work lands within a sequence of CUDA graph submissions."""

import argparse
import json
import sqlite3
from contextlib import closing
from itertools import groupby
from pathlib import Path

import capture
import panel as p
from _fixture import check
from variants import CASES


def timeline(db):
    """Return ranges in nanoseconds relative to the first CUDA API event."""
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master")}
    events = sorted(
        event
        for table in ("CUPTI_ACTIVITY_KIND_DRIVER", "CUPTI_ACTIVITY_KIND_RUNTIME")
        if table in tables
        for event in db.execute(
            f"SELECT start,end,value FROM {table} LEFT JOIN StringIds ON nameId=id"
        )
    )
    check(events and all(a <= b and n for a, b, n in events), "bad CUDA API trace")
    origin = events[0][0]
    kernels = list(
        db.execute(
            "SELECT start,end,graphNodeId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
        )
    )
    check(kernels and all(a <= b for a, b, _ in kernels), "bad kernel trace")
    # The recorded learner owns a single ordered stream. Count kernel
    # duration separately from gaps between kernels and device copies.
    runs = []
    for recorded, seq in groupby(kernels, lambda event: bool(event[2])):
        group = list(seq)
        runs.append(
            {
                "recorded": recorded,
                "count": len(group),
                "start": group[0][0] - origin,
                "end": max(b for _, b, _ in group) - origin,
                "work": sum(b - a for a, b, _ in group),
            }
        )
    return {
        "api": [(a - origin, b - origin, n) for a, b, n in events],
        "kernels": runs,
    }


def record(args, execution, spec, folder):
    folder.mkdir()
    env = p.cfg.profile_environment(execution)
    token = arrays = None
    frames = {}
    results = {}
    for width in (8, 32, 4, 16):
        name = str(width)
        stem = folder / name
        header, result, activity = capture.capture(
            stem, [args.program, "--rolling", name], spec, env
        )
        current, arrays = p.rust_header(header, spec, "gpu", rolling=width)
        if token is None:
            token = current
        check(current == token, "training fixture changed with recording width")
        launches = (p.TIMED - 1) // width
        check(activity["graph_launches"] == launches, "wrong graph count")
        uri = stem.with_suffix(".sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            times = timeline(db)
        check(
            sum(r["count"] for r in times["kernels"] if r["recorded"])
            == activity["graph_nodes"]["kernel"]["calls"],
            "wrong graph kernel count",
        )
        frames[name] = {"activity": activity, "timeline": times}
        results[name] = result
        print(folder.name, name, launches, activity["kernels"]["calls"], flush=True)
    checks = {
        key: p.verify(
            {key: result, "8": results["8"]},
            arrays[0],
            arrays[-1],
            spec["objective"],
            p.TIMED,
            1,
            p.initial_loss(spec, arrays),
            keys=(key, "8"),
        )
        for key, result in results.items()
        if key != "8"
    }
    return {"spec": spec, "fixture": token, "captures": frames, "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.program = args.program.resolve()
    args.workers = 2
    args.jax = False
    execution = p.cfg.configure(args, cuda=True)
    execution["accelerator"] = p.accelerator(0)
    args.output.mkdir()
    runs = {}
    for objective, size in CASES:
        name = f"{objective}-{size}"
        spec = {
            "objective": objective,
            "shape": p.SHAPES[size],
            "rate": 0.004,
            "seed": 41,
            "group": True,
        }
        runs[name] = record(args, execution, spec, args.output / name)
    p.cfg.check_programs(execution, args)
    report = {"execution": execution, "runs": runs}
    with (args.output / "windows.json").open("x") as out:
        print(json.dumps(report, allow_nan=False, separators=(",", ":")), file=out)
    return int(any(not c["close"] for r in runs.values() for c in r["checks"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
