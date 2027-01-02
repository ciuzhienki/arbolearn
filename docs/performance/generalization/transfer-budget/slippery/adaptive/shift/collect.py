"""Refit each history once. Save choices and costs in deterministic panel order."""

import argparse
import lzma
import os
import resource
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HISTORIES = range(100, 164)
BLOCK = 16
REPEATS = 56
TEST = "control::metered::risk::shift::collect"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("need a positive job count")
    args.output.mkdir(exist_ok=True)
    binary = args.binary.resolve(strict=True)
    command = [binary, TEST, "--exact", "--ignored", "--nocapture", "--test-threads=1"]
    start = time.monotonic()

    def run(history):
        env = dict(
            os.environ, ARBOLEARN_HISTORY=str(history), ARBOLEARN_REPEATS=str(REPEATS)
        )
        raw = subprocess.check_output(command, env=env)
        rows = [r for r in raw.splitlines() if r.startswith(b"shift,")]
        if len(rows) != 1 + 20 * (1 + 8 * REPEATS) or not rows[0].startswith(
            f"shift,source,{history},".encode()
        ):
            raise ValueError(f"invalid records for history {history}")
        return b"\n".join(rows) + b"\n"

    with ThreadPoolExecutor(args.jobs) as workers:
        for start_id in HISTORIES[::BLOCK]:
            path = args.output / f"histories-{start_id}.csv.xz"
            with lzma.open(path, "xb", preset=3) as archive:
                for i, payload in enumerate(
                    workers.map(run, range(start_id, start_id + BLOCK)), start=start_id
                ):
                    archive.write(payload)
                    print(i, round(time.monotonic() - start, 2), flush=True)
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
