"""Count graph nodes in diagnostic builds. Exclude their timings from comparisons."""
# usage: python3 -B count.py BINARIES RECORDS | python3 -B count.py --read RECORDS

import argparse
import gzip
import json
import os
from collections import Counter
from pathlib import Path

import monitor
from collect import grid, launch, require, sha
from review import controls

ARMS = ("base", "narrow", "slots")


def nodes(lines):
    """Require the driver to have identified every node of every recorded graph."""
    graphs = []
    total = 0
    for line in lines:
        if line.startswith("graph_nodes "):
            require(total == 0, "missing graph nodes")
            total = int(line.split()[1])
            require(total > 0, "empty graph")
            graphs.append(Counter())
        elif line.startswith("graph_type "):
            require(total > 0, "unexpected graph node")
            total -= 1
            graphs[-1][line.split()[1].removeprefix("CU_GRAPH_NODE_TYPE_")] += 1
    require(total == 0 and graphs, "incomplete graph")
    return graphs


def inputs():
    return [(tag, spec) for panel, tag, spec, _ in grid("development") if panel == 0]


def run(workers, records):
    os.environ.update(
        RAYON_NUM_THREADS="2", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    require(len(os.sched_getaffinity(0)) == 2, "reserve two host CPUs")
    device = monitor.idle()
    programs = {a: sha(workers / a) for a in ARMS}
    require(len(set(programs.values())) == len(ARMS), "identical builds")
    records.mkdir()
    (records / "workers.json").write_text(
        json.dumps({"programs": programs, "device": device}, indent=2)
    )
    for tag, spec in inputs():
        print(tag, spec["method"], spec["task"], spec["sync"], flush=True)
        for arm in ARMS:
            result = launch(
                workers / arm, spec, programs[arm], records / f"{tag}-{arm}.err"
            )
            with gzip.open(
                records / f"{tag}-{arm}.json.gz", "xt", compresslevel=2
            ) as f:
                json.dump(result, f, allow_nan=False)


def summarize(records):
    for tag, spec in inputs():
        values = {}
        report = {}
        for arm in ARMS:
            graphs = nodes((records / f"{tag}-{arm}.err").read_text().splitlines())
            with gzip.open(records / f"{tag}-{arm}.json.gz", "rt") as f:
                row = values[arm] = json.load(f)
            require(row["header"]["problem"]["spec"] == spec, "wrong input")
            diff, moves, returns = controls(values["base"], row)
            report[arm] = {
                "graphs": graphs,
                "different": {k: v["different"] for k, v in diff.items()},
                "moves": moves,
                "returns": returns,
            }
        print(json.dumps([tag, spec, report], sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--read", action="store_true")
    cli.add_argument("programs", nargs="?", type=Path)
    cli.add_argument("records", type=Path)
    options = cli.parse_args()
    if options.read != (options.programs is None):
        cli.error("either pass the directory of diagnostic executables or use --read")
    if not options.read:
        run(options.programs, options.records)
    summarize(options.records)
