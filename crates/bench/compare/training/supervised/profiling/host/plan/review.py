"""Verify CPU plan heap counters and compare the recorded Rust loss trajectories."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[2] / "archive"
sys.path[:0] = [str(HERE.parent), str(ARCHIVE)]

from _audit import outside
from archive import line, restore, sha
from collect import SHAPES, check_worker, heap, require, symbols
from controls.review import table

MARKERS = (
    "arbolearn_burn::supervised::plan::packed",
    "gemm_f32::gemm::f32::fma::gemm_basic",
    "<arbolearn_burn::_matrix::fit::State>::advance",
    "<dyn_stack::mem::MemBuffer>::new",
)


def plan_symbols(program):
    found = {}
    for row in subprocess.check_output(
        ["nm", "-S", "-C", "--defined-only", program], text=True
    ).splitlines():
        parts = row.split(maxsplit=3)
        if len(parts) != 4:
            continue
        # Archived workers carry the original crate name in their symbols.
        symbol = parts[3].replace("mcts_burn::", "arbolearn_burn::")
        if symbol in MARKERS:
            i = MARKERS.index(symbol)
            start, length = int(parts[0], 16), int(parts[1], 16)
            require(i not in found and length > 0, "ambiguous plan symbol")
            found[i] = start, start + length
    require(len(found) == 4, "missing plan symbols")
    scratch = found.pop(3)
    return (program.name, found), (program.name, {0: scratch})


def source(eager, original, plan, planned, baseline):
    worker = symbols(eager)
    stages, scratch = plan_symbols(plan)
    digest = hashlib.sha256()

    def read(root, label):
        blobs = [
            (root / f"{label}.{ext}").read_bytes()
            for ext in ("in", "out", "0001.heap", "0002.heap")
        ]
        for blob in blobs:
            digest.update(hashlib.sha256(blob).digest())
        request, output, *snapshots = blobs
        require(all(b"libtcmalloc.so.4." in x for x in snapshots), "wrong allocator")
        header, trace = check_worker(request, output, SHAPES[label], 33)
        return request, header, trace, snapshots

    rows = []
    for label in SHAPES:
        old, a, first, prior = read(original, label)
        new, b, second, raw = read(planned, label)
        require(
            [heap(x, worker) for x in prior] == baseline[label], "changed original heap"
        )
        build = a["build"] | {"cpu_plan": True, "mlp_plan": True}
        require(old == new and a | {"build": build} == b, "changed fixture or flags")
        rows.append(
            {
                "shape": label,
                "loss_sha256": sha(line([first, second])),
                "heap": [heap(x, stages) for x in raw],
                "scratch": [heap(x, scratch)["counts"][0] for x in raw],
            }
        )
    workers = [sha(p.read_bytes()) for p in (eager, plan)]
    return [{"workers": workers, "inputs": digest.hexdigest()}, *rows]


def delta(pair):
    a, b = pair
    require(
        all(len(v) == 4 and all(type(x) is int and x >= 0 for x in v) for v in pair),
        "invalid counts",
    )
    return [y - x for x, y in zip(a, b, strict=True)]


def totals(snapshots):
    for s in snapshots:
        require(
            s["header"] == list(map(sum, zip(*s["counts"], strict=True))),
            "inconsistent heap header",
        )
    return delta([s["header"] for s in snapshots])


def figures(v):
    return f"{v[-2]:,} / {v[-1]:,}"


def tables(data, baseline):
    meta, *rows = data
    reports = []
    for name in ("joint", "plan"):
        with (ARCHIVE / name / "cpu.jsonl").open("rb") as f:
            reports.append(restore(map(json.loads, f)))
    summary, detail = [], []
    for label, row in zip(SHAPES, rows, strict=True):
        pair = [r[f"joint-{label}-group"][0] for r in reports]
        workers = [p["execution"]["program_sha256"] for p in pair]
        require(row["shape"] == label and workers == meta["workers"], "changed run")
        fixtures, traces = set(), []
        for panel in pair:
            trials = panel["trials"]
            fixtures.update(t["fixture"] for t in trials)
            losses = [t["checks"]["33"]["rust"]["losses"] for t in trials]
            require(all(v == losses[0] for v in losses), "different worker repeats")
            traces.append(losses[0])
        require(
            len(fixtures) == 1 and sha(line(traces)) == row["loss_sha256"],
            "changed trajectory",
        )
        pairs = list(zip(*traces, strict=True))
        require(not any(outside(y, x) for x, y in pairs), "loss outside tolerance")
        gaps = [abs(x - y) for x, y in pairs]
        old, new = totals(baseline[label]), totals(row["heap"])
        counts = [figures(v) for v in (old, new, old[:2], new[:2])]
        summary.append([label, *counts, sum(x > 0 for x in gaps), f"{max(gaps):.6g}"])
        groups = zip(*(s["counts"] for s in row["heap"]), strict=True)
        detail.append([label, *(figures(delta(g)) for g in (*groups, row["scratch"]))])
    yield table(
        "Shape,Flex,Plan,Flex Live,Plan Live,Changed Losses,Maximum Gap", summary
    )
    yield table("Shape,Tensor Access,GEMM,Adam,Other,Buffer Tally", detail)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--raw", type=Path, nargs=4, metavar=("FLEX", "ORIGINAL", "PLAN", "PLANNED")
    )
    args = cli.parse_args()
    base = (HERE.parent / "counts.jsonl").read_bytes().splitlines()[1:]
    baseline = {x["shape"]: x["heap"] for x in map(json.loads, base)}
    archive = (HERE / "counts.jsonl").read_bytes()
    if args.raw:
        require(
            archive == b"".join(map(line, source(*args.raw, baseline))),
            "different raw capture",
        )
    doc = (HERE / "README.md").read_text()
    require(sha(archive) in doc, "different summary")
    for block in tables(map(json.loads, archive.splitlines()), baseline):
        output = "\n".join(block)
        require(output in doc, "stale table")
        print(output, end="\n\n")


if __name__ == "__main__":
    main()
