"""Repeat the T4 queue diagnostic from the repository root with a patched q_control."""

import csv
import json
import math
import os
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "crates/bench/compare/training"))
from control_config import call, process, read, scheduling, time_by_thread

SPEC = {
    "engine": "gradient",
    "boundary": "fit",
    "inference": "graph",
    "method": "double",
    "task": "lake",
    "steps": 35,
    "group_steps": 7,
    "batch": 17,
    "hidden": 31,
    "sync": 8,
    "seed": 41,
}
WARM, COUNT, GROUPS = 48, 73, 5


def measurements(lines, times, trace):
    groups = []
    for line in lines:
        if line.startswith("FIRST "):
            _, width, payload = line.split(" ", 2)
            row = json.loads(payload)
            if (
                int(width) != 7
                or len(row) != 8
                or row[:2] != [6, 6]
                or any(type(t) is not int or t < 0 for t in row)
            ):
                raise ValueError("incomplete projection coverage")
            groups.append(row)
    if len(groups) != ((WARM + COUNT + 1) * GROUPS if trace else 0):
        raise ValueError("unexpected trace count")
    if len(times) != COUNT or any(type(t) is not int or t <= 0 for t in times):
        raise ValueError("invalid fit times")
    for i, wall in enumerate(times, WARM):
        start = i * GROUPS
        rows = groups[start : start + GROUPS]
        if sum(sum(row[2:]) for row in rows) > wall:
            raise ValueError("projection phases exceed fit")
        yield wall, sum(row[3] for row in rows)


def worker(program, trace, release):
    env = os.environ.copy()
    for key, on in (("MCTS_QUEUE_TRACE", trace), ("MCTS_GROUP_RELEASE", release)):
        env.pop(key, None)
        if on:
            env[key] = "1"
    command = [str(program.resolve()), json.dumps(SPEC), "--serve"]
    with tempfile.TemporaryFile("w+t") as log:
        with process(command, stderr=log, env=env) as child:
            header = read(child)
            call(child, {"train": WARM})
            before = scheduling(child)
            result = call(child, {"train": COUNT})
            after = scheduling(child)
            weights = call(child, "verify")
        log.seek(0)
        fits = list(measurements(log, result["times_ns"], trace))
    key = str(child.pid)
    [caller] = time_by_thread({key: before[key]}, {key: after[key]})
    active = time_by_thread(before, after)
    [service] = [row for row in active if row["thread"].startswith("DSD-")]
    outputs = (
        header["problem"],
        header["weights"],
        result["values"],
        result["losses"],
        weights["online"],
        weights["target"],
    )
    return outputs, fits, caller, service


def summary(trace, sequence, slot, fits, caller, service):
    times = sorted(t for t, _ in fits)
    slow = [row for row in fits if row[0] > 50_000_000]
    normal = [row for row in fits if row[0] <= 50_000_000]

    def excess(key):
        if trace and slow and normal:
            delta = statistics.mean(x[key] for x in slow) - statistics.mean(
                x[key] for x in normal
            )
            return round(delta / 1e6, 3)
        return ""

    return {
        "screen": "trace" if trace else "plain",
        "order": sequence,
        "position": slot,
        "arm": sequence[slot - 1],
        "median_ms": round(statistics.median(times) / 1e6, 3),
        "p95_ms": round(times[math.ceil(COUNT * 0.95) - 1] / 1e6, 3),
        "slow": len(slow),
        "extra_fit_ms": excess(0),
        "extra_alloc_ms": excess(1),
        "fit_sum_ms": round(sum(times) / 1e6, 3),
        "alloc_sum_ms": round(sum(t for _, t in fits) / 1e6, 3) if trace else "",
        "caller_cpu_ms": round(caller["cpu_ms"], 3),
        "caller_wait_ms": round(caller["runnable_ms"], 3),
        "service_cpu_ms": round(service["cpu_ms"], 3),
        "service_wait_ms": round(service["runnable_ms"], 3),
    }


def main(program):
    reference = None
    rows = []
    for trace in (True, False):
        for sequence in ("ABAB", "BABA"):
            for slot, arm in enumerate(sequence, 1):
                output, *args = worker(program, trace, arm == "B")
                if reference is not None and output != reference:
                    raise ValueError("training outputs or inputs differ")
                reference = output
                rows.append(summary(trace, sequence, slot, *args))
    writer = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
