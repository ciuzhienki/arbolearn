"""Diagnose process and clock effects on the development inputs."""
# usage: python3 -B interleave.py RECORDS [BASE CANDIDATE]

import argparse
import contextlib
import gzip
import json
import math
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

import monitor
from collect import ARMS, grid, require, sha
from graphics import call
from review import controls


def record(files, programs, root, tag, spec, order):
    workers = {}
    rows = {}
    for arm in order:
        log = files.enter_context((root / f"{tag}-{arm}.err").open("xb"))
        program, digest = programs[arm]
        workers[arm] = files.enter_context(
            subprocess.Popen(
                ["q_control", json.dumps(spec, sort_keys=True), "--serve"],
                executable=program.resolve(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                env=dict(os.environ, CUBECL_ENVIRONMENT="q-control-" + digest[:16]),
            )
        )
        rows[arm] = {"header": call(workers[arm]), "extra": [], "blocks": []}
    for field, size in (("warmup", 1), ("warm", 3)):
        for arm in order:
            rows[arm][field] = call(workers[arm], {"train": size})
    totals = dict.fromkeys(ARMS, 0)
    for i in range(1000):
        if min(totals.values()) >= 80_000_000:
            break
        for arm in order[:: (-1 if i % 2 else 1)]:
            if totals[arm] < 80_000_000:
                part = call(workers[arm], {"train": 4})
                totals[arm] += sum(part["times_ns"])
                rows[arm]["extra"].append(part)
    require(min(totals.values()) >= 80_000_000, "preconditioning failed")
    for i in range(12):
        for arm in order[:: (-1 if i % 2 else 1)]:
            begin = time.time_ns()
            result = call(workers[arm], {"train": 7})
            rows[arm]["blocks"].append([begin, time.time_ns(), result])
    for arm in order:
        row = rows[arm]
        row["model"] = call(workers[arm], "verify")
        row["quality"] = call(workers[arm], {"score": row["blocks"][-1][2]["values"]})
    with gzip.open(root / f"{tag}.json.gz", "xt", compresslevel=2) as f:
        json.dump(rows, f, allow_nan=False)
    return workers


def collect(root, paths):
    os.environ.update(RAYON_NUM_THREADS="2", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    require(len(os.sched_getaffinity(0)) == 2, "affinity")
    device = monitor.idle()
    programs = {a: (p, sha(p)) for a, p in zip(ARMS, paths, strict=True)}
    workers = {a: v[1] for a, v in programs.items()}
    require(len(set(workers.values())) == 2, "duplicate program")
    root.mkdir()
    (root / "design.json").write_text(
        json.dumps({"workers": workers, "device": device})
    )
    with monitor.sample(root / "device.csv"):
        for _, tag, spec, order in grid("development"):
            print("collect", tag, flush=True)
            with contextlib.ExitStack() as stack:
                children = record(stack, programs, root, tag, spec, order)
            require(all(c.returncode == 0 for c in children.values()), "child failed")


def review(root):
    groups = defaultdict(list)
    for group, tag, spec, order in grid("development"):
        with gzip.open(root / f"{tag}.json.gz", "rt") as f:
            rows = json.load(f)
        clock = 0
        blocks = {a: [] for a in ARMS}
        pooled = {a: [] for a in ARMS}
        for a in ARMS:
            require(rows[a]["header"]["problem"]["spec"] == spec, "wrong replay")
            require(len(rows[a]["blocks"]) == 12, "block count")
            rows[a]["fit"] = rows[a]["blocks"][-1][2]
        for i in range(12):
            for a in order[:: (-1 if i % 2 else 1)]:
                start, stop, result = rows[a]["blocks"][i]
                require(clock <= start < stop, "wrong order")
                clock = stop
                for key in ("losses", "values"):
                    require(
                        json.dumps(result[key]) == json.dumps(rows[a]["fit"][key]),
                        "unstable",
                    )
                times = result["times_ns"]
                require(len(times) == 7 and min(times) > 0, "fit count")
                blocks[a].append(median(times))
                pooled[a].extend(times)
        gaps, moves, returns = controls(*(rows[a] for a in ARMS))
        require(not moves and not any(returns.values()), "changed policy")
        require(not any(d["different"] for d in gaps.values()), "numerical change")
        paired = [y / x for x, y in zip(*blocks.values(), strict=True)]
        base, test = (sorted(t)[math.ceil(0.95 * len(t)) - 1] for t in pooled.values())
        first = 0 if order[0] == "base" else 1
        metrics = [
            median(paired),
            test / base,
            median(paired[first::2]),
            median(paired[1 - first :: 2]),
        ]
        print(
            tag,
            spec["task"],
            spec["steps"],
            spec["sync"],
            *[round(x, 5) for x in metrics],
        )
        if spec["method"] == "double" and spec["sync"] == 8:
            groups[group].append(metrics)
    require(
        len(groups) == 2 and all(len(g) == 6 for g in groups.values()), "primary cases"
    )
    all_stats = [
        [geometric_mean(xs) for xs in zip(*g, strict=True)] for g in groups.values()
    ]
    print("double", *map(median, zip(*all_stats, strict=True)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("program", nargs="*", type=Path)
    args = cli.parse_args()
    if args.program:
        collect(args.directory, args.program)
    review(args.directory)
