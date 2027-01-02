"""Reapply the frozen suite with an independent key and dedicated startup checks."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import jobs
from collect import collect, invoke

# Both layouts appear once per panel. The second shape has more concurrent lanes.
STARTS = ("a0-dense-0", "a1-island-0", "b3-shift-0", "b2-shift-0")


def startup(rows):
    for k in range(4):
        for j in range(4):
            name = STARTS[(k + j) % len(STARTS)]
            command = next(r for r in rows if r[0] == name)
            for arm in (0, 1):
                yield (*command[:-1], command[-1] ^ ((k + arm) % 2))


def run(binary, records):
    # Resolve the second commitment and source manifest relative to this protocol.
    jobs.HERE = HERE
    rows = jobs.requests(jobs.verify_inputs())
    collect(binary, records)
    meta = json.loads((records / "run.json").read_text())
    with (records / "startup.tsv").open("xb") as out:
        for line in startup(rows):
            with tempfile.TemporaryDirectory() as folder:
                invoke(
                    binary,
                    jobs.lines([line]),
                    0,
                    out,
                    CUDA_CACHE_PATH=folder,
                    XDG_CACHE_HOME=folder,
                )
    jobs.require(jobs.digest(binary.read_bytes()) == meta["binary"], "changed binary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    run(args.binary.resolve(strict=True), args.records)
