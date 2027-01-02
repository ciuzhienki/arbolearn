"""Run all paired arms before decoding any treatment effects."""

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
LOSSES = ("huber", "centered", "pairwise", "ranking")
CLOCKS = ("7", "14", "28", "stable", "reverse")
METHODS = ("double", "dqn")


def cases(first, initial, count):
    for offset in range(1, count + 1):
        for task, batch in BATCH.items():
            for method in METHODS:
                yield (
                    {
                        "task": task,
                        "method": method,
                        "engine": "schedule",
                        "boundary": "fit",
                        "inference": "resident",
                        "seed": first + offset,
                        "batch": batch,
                        "hidden": 127,
                        "gamma": 0.95,
                        "rate": 0.004,
                        "steps": 1024,
                        "sync": 14,
                    },
                    initial + offset,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("first", type=int)
    parser.add_argument("initial", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if min(args.jobs, args.count) < 1 or min(args.first, args.initial) < 0:
        parser.error("need positive counts and nonnegative seed bases")
    binary = args.binary.resolve(strict=True)
    env = dict(os.environ, RAYON_NUM_THREADS="1")
    start = time.monotonic()

    def run(case):
        spec, seed = case
        command = [binary, "--decisions", str(seed), json.dumps(spec)]
        raw = subprocess.check_output(command, env=env)
        row = json.loads(raw)
        if row["spec"] != spec or row["model_seed"] != seed:
            raise ValueError("unexpected input")
        if set(row["arms"]) != set(LOSSES) or any(
            set(group) != set(CLOCKS) for group in row["arms"].values()
        ):
            raise ValueError("missing arm")
        return raw

    inputs = cases(args.first, args.initial, args.count)
    with (
        lzma.open(args.output, "xb", preset=3) as stream,
        ThreadPoolExecutor(args.jobs) as workers,
    ):
        for i, result in enumerate(workers.map(run, inputs), start=1):
            stream.write(result)
            if i % 48 == 0:
                print(i, "cases", round(time.monotonic() - start, 2), flush=True)
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(
        json.dumps(
            {
                "cases": i,
                "fits": i * len(LOSSES) * len(CLOCKS),
                "wall_s": time.monotonic() - start,
                "user_s": used.ru_utime,
                "sys_s": used.ru_stime,
            }
        )
    )


if __name__ == "__main__":
    main()
