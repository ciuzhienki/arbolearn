# usage: python3 -BS replay.py (--worker FILE | --records DIRECTORY)
"""Compare a four-seed CPU replay with the matching development rows."""

import argparse
import hashlib
import json
import lzma
from pathlib import Path

from collect import one
from records import HERE, TASKS, identity, require, seeds


def replay(worker, records):
    first, second = seeds(HERE / "seeds.tsv")["development"]
    if worker is not None:
        payload = b"".join(
            one(worker.resolve(strict=True), first + i, second + i, {}) for i in (1, 3)
        )
    else:
        with lzma.open(records / "development.jsonl.xz") as stream:
            payload = b"".join(stream.readline() for _ in range(6))
    lines = payload.splitlines()
    require(len(lines) == 6, "expected six task pairs")
    for k, line in enumerate(lines):
        start = 1 + 2 * (k // 3)
        identity(json.loads(line), tuple(TASKS)[k % 3], first + start, second + start)
    return f"{hashlib.sha256(payload).hexdigest()}  first-four.jsonl"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="python3 -BS replay.py (--worker FILE | --records DIRECTORY)",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--worker", type=Path)
    group.add_argument("--records", type=Path)
    args = parser.parse_args()
    print(replay(args.worker, args.records))
