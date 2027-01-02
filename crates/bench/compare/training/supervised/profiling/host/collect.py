"""Reduce private profile files to counts. Never export paths or stack frames."""

import argparse
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "archive")]

from _audit import finite, require
from control_profile_trace import heap_header
from flex.review import JOINT

SHAPES = {key.removeprefix("joint-"): dims for key, dims in JOINT.items()}
PHASES = ("forward", "backward", "optimizer", "other")
FIELDS = ("live_objects", "live_bytes", "allocated_objects", "allocated_bytes")
MARKERS = (
    "<arbolearn_burn::supervised::heads::Heads>::loss::",
    "<arbolearn_burn::_adam::check::Losses>::backward::",
    "<burn_optim::optim::module::module_optimizer::ModuleOptimizer>::step::",
)
PROCESSES = 96


def symbols(program):
    output = subprocess.check_output(["nm", "-S", "-C", "--defined-only", program])
    ranges = {}
    for line in output.decode().splitlines():
        row = line.split(maxsplit=3)
        if len(row) != 4 or row[2] not in ("t", "T", "W"):
            continue
        # Archived workers carry the original crate name in their symbols.
        symbol = row[3].replace("mcts_burn::", "arbolearn_burn::")
        for phase, marker in enumerate(MARKERS):
            if symbol.startswith(marker):
                require(phase not in ranges, "ambiguous phase symbol")
                start, length = int(row[0], 16), int(row[1], 16)
                require(length > 0, "missing symbol length")
                ranges[phase] = start, start + length
    require(len(ranges) == len(MARKERS), "missing worker symbols")
    return program.name, ranges


def classifier(worker, mappings):
    name, ranges = worker
    bases, code = [], []
    for line in mappings.splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) != 6 or Path(parts[5]).name != name:
            continue
        start, end = (int(x, 16) for x in parts[0].split("-"))
        if int(parts[2], 16) == 0:
            bases.append(start)
        if "x" in parts[1]:
            code.append((start, end))
    require(len(bases) == 1, "expected one worker image")
    base = bases[0]
    for lo, hi in ranges.values():
        require(
            any(a <= base + lo < base + hi <= b for a, b in code),
            "phase outside executable mapping",
        )

    def phase(stack):
        seen = [
            i
            for i, (lo, hi) in ranges.items()
            if any(base + lo <= pc < base + hi for pc in stack)
        ]
        require(len(seen) <= 1, "overlapping phase markers")
        return seen[0] if seen else len(MARKERS)

    return phase


def cpu(data, worker):
    require(
        struct.unpack_from("<5Q", data) == (0, 3, 0, 500, 0), "unexpected CPU header"
    )
    i, rows = 40, []
    while True:
        n, depth = struct.unpack_from("<QQ", data, i)
        require(1 <= depth <= 1000, "invalid stack depth")
        stack = struct.unpack_from(f"<{depth}Q", data, i + 16)
        i += 16 + 8 * depth
        if not n:
            require(stack == (0,), "invalid CPU terminator")
            break
        # The interrupted instruction is exact. Caller addresses point past a call.
        rows.append((n, [stack[0], *(x - 1 for x in stack[1:])]))
    tag = classifier(worker, data[i:].decode())
    counts = [0] * len(PHASES)
    for n, stack in rows:
        counts[tag(stack)] += n
    require(sum(counts) > 0, "empty CPU profile")
    return counts


def heap(data, worker):
    body, mappings = data.decode().split("MAPPED_LIBRARIES:")
    tag = classifier(worker, mappings)
    header, *rows = body.splitlines()
    totals = heap_header(header)
    counts = [[0] * len(FIELDS) for _ in PHASES]
    for line in rows:
        if not line.strip():
            continue
        values, frames = line.split("@")
        row = heap_header("heap profile: " + values)
        stack = [int(x, 16) - 1 for x in frames.split()]
        require(stack, "missing heap stack")
        block = counts[tag(stack)]
        for i, field in enumerate(FIELDS):
            block[i] += row[field]
    header = [totals[k] for k in FIELDS]
    require(
        header == list(map(sum, zip(*counts, strict=True))),
        "heap counters do not add up",
    )
    return {"header": header, "counts": counts}


def check_worker(requests, result, shape, steps):
    spec = {
        "shape": shape,
        "objective": "joint",
        "seed": 41,
        "rate": 0.004,
        "group": True,
    }
    require(
        list(map(json.loads, requests.splitlines()))
        == [spec, [steps, 2, False], [steps, 1, False, True]],
        "wrong capture requests",
    )
    header, warm, profiled = map(json.loads, result.splitlines())
    build = header["build"]
    require(
        header["spec"] == spec
        and header["backend"] == "cpu"
        and header["packed_schedule"] is True
        and header["rolling_width"] is None
        and header["gradient_graph"] is False
        and build["cpu_fast"]
        and build["checked_gradients"]
        and not build["debug_assertions"],
        "wrong worker configuration",
    )
    (trace,) = profiled["traces"]
    require(
        len(trace) == steps
        and all(finite(x) and x >= 0 for x in trace)
        and warm["traces"] == [trace, trace],
        "different warmup or profiled loss",
    )
    del header["setup_ns"]
    return header, trace[:33]


def collect(program, samples, snapshots):
    worker = symbols(program)
    digest = hashlib.sha256()

    def read(path):
        data = path.read_bytes()
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
        return data

    require(
        {p.name for p in samples.glob("*.prof")}
        == {f"{label}-{i}.prof" for label in SHAPES for i in range(1, PROCESSES + 1)}
        and {p.name for p in snapshots.glob("*.heap")}
        == {f"{label}.{i:04}.heap" for label in SHAPES for i in (1, 2)},
        "missing or extra profiles",
    )
    results = []
    for label, shape in SHAPES.items():
        outputs = [
            check_worker(
                read(root / f"{label}.in"), read(root / f"{label}.out"), shape, steps
            )
            for root, steps in ((samples, 129), (snapshots, 33))
        ]
        require(outputs[0] == outputs[1], "worker fixture or loss prefix differs")
        blocks = [
            cpu(read(samples / f"{label}-{i}.prof"), worker)
            for i in range(1, PROCESSES + 1)
        ]
        heaps = [heap(read(snapshots / f"{label}.{i:04}.heap"), worker) for i in (1, 2)]
        results.append({"shape": label, "cpu": blocks, "heap": heaps})
    meta = {
        "program_sha256": hashlib.sha256(program.read_bytes()).hexdigest(),
        "source_sha256": digest.hexdigest(),
        "phases": list(PHASES),
        "heap_fields": list(FIELDS),
    }
    return [meta, *results]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker", type=Path)
    cli.add_argument("cpu_directory", type=Path)
    cli.add_argument("heap_directory", type=Path)
    args = cli.parse_args()
    for result in collect(args.worker, args.cpu_directory, args.heap_directory):
        print(json.dumps(result, separators=(",", ":")))
