"""Verify the anonymous counters and render CPU sample and heap allocation tables."""

import argparse
import hashlib
import itertools
import json
import lzma
import re
import statistics
from pathlib import Path

from collect import FIELDS, HERE, PHASES, PROCESSES, SHAPES, require
from control_profile_trace import heap_header
from controls.review import table


def vector(row):
    require(
        len(row) == 4 and all(type(x) is int and x >= 0 for x in row),
        "invalid counts",
    )


def cpu_row(shape, blocks):
    require(len(blocks) == PROCESSES, "wrong process count")
    for block in blocks:
        vector(block)
        require(sum(block) > 0, "missing samples")
    weights = list(map(sum, blocks))
    counts = list(map(sum, zip(*blocks, strict=True)))
    total = sum(counts)
    spread = " / ".join(f"{op(weights):g}" for op in (min, statistics.median, max))
    return [shape, f"{total:,}", spread, *(f"{n:,} ({n / total:.1%})" for n in counts)]


def heap_row(shape, snapshots):
    before, after = snapshots
    for snap in snapshots:
        counts = snap["counts"]
        require(len(counts) == len(PHASES), "wrong phase count")
        vector(snap["header"])
        for row in counts:
            vector(row)
            require(row[0] <= row[2] and row[1] <= row[3], "invalid live count")
        require(
            snap["header"] == list(map(sum, zip(*counts, strict=True))),
            "heap counters do not add up",
        )
    changes = []
    for start, end in zip(
        [*before["counts"], before["header"]],
        [*after["counts"], after["header"]],
        strict=True,
    ):
        objects, size = end[2] - start[2], end[3] - start[3]
        require(min(objects, size) >= 0, "decreasing allocation counter")
        changes.append(f"{objects:,} / {size:,}")
    live = [after["header"][j] - before["header"][j] for j in (0, 1)]
    return [shape, *changes, f"{live[0]:,} / {live[1]:,}"]


def tables(data):
    meta, *rows = map(json.loads, data.splitlines())
    require(
        meta["phases"] == list(PHASES)
        and meta["heap_fields"] == list(FIELDS)
        and all(
            re.fullmatch("[a-f0-9]{64}", meta[k])
            for k in ("source_sha256", "program_sha256")
        ),
        "invalid summary header",
    )
    cpu, heap = [], []
    for shape, row in zip(SHAPES, rows, strict=True):
        require(row["shape"] == shape, "wrong shape order")
        cpu.append(cpu_row(shape, row["cpu"]))
        heap.append(heap_row(shape, row["heap"]))
    return "\n\n".join(
        (
            "\n".join(
                table("Shape,Samples,Per Process,Forward,Backward,Optimizer,Other", cpu)
            ),
            "\n".join(
                table("Shape,Forward,Backward,Optimizer,Other,Total,Live Change", heap)
            ),
        )
    )


def prediction_table(data):
    """Read cumulative counters at successive call boundaries for both layouts."""
    points = [heap_header(line) for line in data.decode("ascii").splitlines()]
    require(len(points) == 17 and not any(points[0].values()), "wrong output snapshots")
    changes = []
    for before, after in itertools.pairwise(points):
        row = [after[k] for k in FIELDS[:2]] + [
            after[k] - before[k] for k in FIELDS[2:]
        ]
        vector(row)
        changes.append(row)
    rows = []
    for i, n in enumerate((1, 17, 128, 512)):
        dense, owned, repeat_owned, repeat_dense = changes[4 * i : 4 * i + 4]
        require(
            dense == repeat_dense and owned == repeat_owned, "order changed counters"
        )
        require(
            dense[:2] == [1, n * 32] and owned[:2] == [n + 1, n * 56],
            "wrong live output bytes",
        )
        require(
            owned[2] - dense[2] == n + 1 and owned[3] - dense[3] == n * 56,
            "wrong allocation difference",
        )
        rows.append(
            [
                n,
                *[
                    f"{row[j]:,} / {row[j + 1]:,}"
                    for j in (2, 0)
                    for row in (dense, owned)
                ],
            ]
        )
    return "\n".join(table("Rows,Dense,Owned,Dense Live,Owned Live", rows))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("summary", nargs="?", type=Path, help="render another capture")
    args = cli.parse_args()
    data = (args.summary or HERE / "counts.jsonl").read_bytes()
    output = tables(data)
    if args.summary is None:
        doc = (HERE / "README.md").read_text()
        require(hashlib.sha256(data).hexdigest() in doc, "changed summary")
        with lzma.open(HERE.parents[1] / "flex/columns/runs.jsonl.xz") as paired:
            worker = json.loads(paired.readline())["execution"]["program_sha256"]
        require(
            json.loads(data.splitlines()[0])["program_sha256"] == worker,
            "changed worker",
        )
        header = (HERE / "outputs.txt").read_bytes()
        require(
            hashlib.sha256(header).hexdigest() in doc, "changed prediction snapshots"
        )
        output += "\n\n" + prediction_table(header)
        require(all(block in doc for block in output.split("\n\n")), "stale table")
    print(output)


if __name__ == "__main__":
    main()
