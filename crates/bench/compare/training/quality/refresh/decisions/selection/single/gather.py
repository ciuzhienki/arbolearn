"""Collect the predeclared checkpoint and single-network readouts."""

import argparse
import json
import lzma
import os
import resource
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TASKS = {"cliff": 148, "lake": 44, "inventory": 55}
LOSSES = ("huber", "ranking")
STEPS = {d: tuple(range(1536 - 8 * d, 1537, d)) for d in (128, 140)}
UNION = sorted(set().union(*STEPS.values()))


def verify(row, task, replay, initial):
    spec = {
        "task": task,
        "seed": replay,
        "batch": TASKS[task],
        "engine": "schedule",
        "method": "double",
        "boundary": "fit",
        "inference": "resident",
        "hidden": 127,
        "rate": 0.004,
        "gamma": 0.95,
        "steps": 1536,
        "sync": 28,
    }
    if row["spec"] != spec or row["model_seed"] != initial:
        raise ValueError("unmatched learner")
    for loss, (name, snapshots, compressed) in zip(LOSSES, row["trials"], strict=True):
        if name != loss or [t for t, _ in snapshots] != UNION:
            raise ValueError("incomplete trajectory")
        for stride, (d, *items) in zip(STEPS, compressed, strict=True):
            if (
                d != stride
                or len(items) != 3
                or any(len(x) != TASKS[task] for x in items)
            ):
                raise ValueError("incomplete readouts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("first", type=int)
    parser.add_argument("second", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if min(args.jobs, args.count) < 1 or min(args.first, args.second) < 0:
        parser.error("invalid counts or seeds")
    cmd = [
        args.binary.resolve(strict=True),
        "--ignored",
        "--exact",
        "tests::average::collect",
        "--nocapture",
        "--test-threads=1",
    ]

    def one(i):
        a, b = args.first + i, args.second + i
        raw = subprocess.check_output(
            cmd,
            env=dict(
                os.environ,
                RAYON_NUM_THREADS="1",
                ARBOLEARN_REPLAY=str(a),
                ARBOLEARN_INITIAL=str(b),
            ),
        )
        rows = [line[7:] for line in raw.splitlines() if line.startswith(b"single,")]
        for task, line in zip(TASKS, rows, strict=True):
            verify(json.loads(line), task, a, b)
        return b"\n".join(rows) + b"\n"

    start = time.monotonic()
    with (
        lzma.open(args.archive, "xb", preset=3) as dst,
        ThreadPoolExecutor(args.jobs) as pool,
    ):
        for i, payload in enumerate(pool.map(one, range(1, args.count + 1)), 1):
            dst.write(payload)
            if i % 16 == 0:
                print(i, "pairs", round(time.monotonic() - start, 2), flush=True)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(
        "wall_s",
        time.monotonic() - start,
        "user_s",
        usage.ru_utime,
        "sys_s",
        usage.ru_stime,
    )


if __name__ == "__main__":
    main()
