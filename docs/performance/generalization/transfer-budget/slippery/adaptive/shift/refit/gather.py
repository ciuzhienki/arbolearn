"""Evaluate each source history once, in ascending history order."""

import argparse
import lzma
import os
import resource
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HISTORIES = range(200, 296)
TEST = "control::metered::risk::shift::correspondence::refit::collect"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("need positive jobs")
    cmd = [
        args.binary.resolve(strict=True),
        "--exact",
        TEST,
        "--ignored",
        "--nocapture",
        "--test-threads=1",
    ]

    def evaluate(h):
        raw = subprocess.check_output(
            cmd, env=dict(os.environ, ARBOLEARN_HISTORY=str(h))
        )
        lines = [s for s in raw.splitlines() if s.startswith(b"refit,")]
        if not lines or not lines[0].startswith(f"refit,source,{h},".encode()):
            raise ValueError(h)
        return b"\n".join(lines) + b"\n"

    start = time.monotonic()
    with (
        lzma.open(args.archive, "xb", preset=3) as file,
        ThreadPoolExecutor(args.jobs) as pool,
    ):
        for h, payload in zip(HISTORIES, pool.map(evaluate, HISTORIES), strict=True):
            file.write(payload)
            if (h + 1) % 8 == 0:
                print(h, round(time.monotonic() - start, 2), flush=True)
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
