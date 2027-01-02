"""Train every arm through the last checkpoint without observing its value."""

import argparse
import json
import lzma
import os
import resource
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BATCH = {"cliff": 148, "lake": 44, "inventory": 55}
ARMS = [(loss, clock) for loss in ("huber", "ranking") for clock in (14, 28)]
STEPS = tuple(range(512, 1537, 128))


def cases(first, second, count):
    for i in range(1, count + 1):
        yield first + i, second + i


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("first", type=int)
    parser.add_argument("second", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if min(args.count, args.jobs) < 1 or min(args.first, args.second) < 0:
        parser.error("invalid counts or seeds")
    cmd = [
        args.binary.resolve(strict=True),
        "--exact",
        "snapshots::collect",
        "--ignored",
        "--nocapture",
        "--test-threads=1",
    ]

    def run(seeds):
        a, b = seeds
        env = dict(
            os.environ,
            ARBOLEARN_REPLAY=str(a),
            ARBOLEARN_INITIAL=str(b),
            RAYON_NUM_THREADS="1",
        )
        raw = subprocess.check_output(cmd, env=env)
        lines = [r[9:] for r in raw.splitlines() if r.startswith(b"snapshot,")]
        for task, payload in zip(BATCH, lines, strict=True):
            row = json.loads(payload)
            if (row["spec"]["task"], row["spec"]["seed"], row["model_seed"]) != (
                task,
                a,
                b,
            ):
                raise ValueError("seed mismatch")
            for pair, (loss, clock, states) in zip(ARMS, row["arms"], strict=True):
                if (loss, clock) != pair or tuple(s[0] for s in states) != STEPS:
                    raise ValueError("missing checkpoint")
        return b"\n".join(lines) + b"\n"

    start = time.monotonic()
    with (
        lzma.open(args.archive, "xb", preset=3) as file,
        ThreadPoolExecutor(args.jobs) as pool,
    ):
        for i, result in enumerate(
            pool.map(run, cases(args.first, args.second, args.count)), 1
        ):
            file.write(result)
            if i % 16 == 0:
                print(i, "pairs", round(time.monotonic() - start, 2), flush=True)
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(
        "wall_s",
        time.monotonic() - start,
        "user_s",
        used.ru_utime,
        "sys_s",
        used.ru_stime,
    )


if __name__ == "__main__":
    main()
