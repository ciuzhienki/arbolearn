"""Save both trajectories together so exchanging clocks preserves the block."""

import argparse
import json
import lzma
import os
import resource
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KEYS = ("REPLAY", "INITIAL", "PEER_REPLAY", "PEER_INITIAL")
TASKS = ("cliff", "lake", "inventory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("base", type=int, nargs=4)
    parser.add_argument("count", type=int)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if min(args.base) < 0 or min(args.jobs, args.count) < 1:
        parser.error("invalid seeds or counts")
    cmd = [
        args.binary.resolve(strict=True),
        "--exact",
        "reuse::exchange::collect",
        "--ignored",
        "--nocapture",
        "--test-threads=1",
    ]

    def run(i):
        seeds = [s + i for s in args.base]
        env = {**os.environ, "RAYON_NUM_THREADS": "1"}
        env.update({f"ARBOLEARN_{k}": str(v) for k, v in zip(KEYS, seeds, strict=True)})
        data = subprocess.check_output(cmd, env=env)
        lines = [
            line[9:] for line in data.splitlines() if line.startswith(b"exchange,")
        ]
        for task, line in zip(TASKS, lines, strict=True):
            block = json.loads(line)
            for row, a, b in zip(block, seeds[::2], seeds[1::2], strict=True):
                if (row["spec"]["task"], row["spec"]["seed"], row["model_seed"]) != (
                    task,
                    a,
                    b,
                ):
                    raise ValueError("seed mismatch")
            for own, peer in zip(block, reversed(block), strict=True):
                if own["arms"]["swap"]["copies"] != peer["arms"]["stable"]["copies"]:
                    raise ValueError("mismatched clocks")
        return b"\n".join(lines) + b"\n"

    start = time.monotonic()
    with (
        lzma.open(args.archive, "xb", preset=3) as dst,
        ThreadPoolExecutor(args.jobs) as pool,
    ):
        for i, data in enumerate(pool.map(run, range(1, args.count + 1)), 1):
            dst.write(data)
            if i % 8 == 0:
                print(i, "blocks", round(time.monotonic() - start, 2), flush=True)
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
