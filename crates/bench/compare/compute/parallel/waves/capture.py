"""Collect on CUDA. The ordinary reviewer never initializes the GPU."""

import argparse
import gzip
import json
import platform
import secrets
import sys
import time
from pathlib import Path

import monitor
from workload import (
    HERE,
    PANELS,
    checked,
    commitment,
    dump,
    line,
    listing,
    load,
    profiles,
    requests,
    require,
    sha,
    sources,
    workloads,
)


def lock(keys):
    dump(keys, {p: secrets.token_hex(32) for p in PANELS})
    dump(HERE / "commitments.json", commitment(load(keys)))
    with (HERE / "source.sha256").open("xb") as f:
        f.write(sources())


def collect(args):
    frozen = sources()
    checked(HERE / "source.sha256", frozen)
    binary = args.worker.resolve(strict=True)
    if args.record:
        require(args.keys, "provide the committed key file")
    reveals = load(args.keys if args.record else HERE / "reveals.json")
    panels = workloads(reveals)
    folder = args.output
    folder.mkdir(parents=True)
    runtime = {
        "binary": sha(binary.read_bytes()),
        "source": sha(frozen),
        "keys": commitment(reveals),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "system": platform.system(),
        "board": monitor.board(),
        "started": time.time_ns(),
    }
    data = requests(panels)
    raw, runtime["elapsed"] = monitor.worker([binary, "paired"], data)
    (folder / "paired.txt.gz").write_bytes(gzip.compress(raw, mtime=0))
    results = []
    for key, mode in profiles(reveals):
        result = monitor.run([binary, mode], line(key, panels[key]))
        results.append(result)
    (folder / "sensors.json.gz").write_bytes(
        gzip.compress(
            json.dumps(results, sort_keys=True, allow_nan=False).encode(), mtime=0
        )
    )
    require(
        sources() == frozen and sha(binary.read_bytes()) == runtime["binary"],
        "changed during run",
    )
    runtime["finished"] = time.time_ns()
    dump(folder / "runtime.json", runtime)
    if args.record:
        dump(HERE / "reveals.json", reveals)
        with (HERE / "records.sha256").open("xb") as f:
            f.write(listing(folder, folder.iterdir()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    cmd.add_parser("freeze").add_argument("keys", type=Path)
    run = cmd.add_parser("run")
    run.add_argument("worker", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--record", action="store_true")
    run.add_argument("--keys", type=Path)
    cmd.add_parser("cells")
    args = parser.parse_args()
    if args.command == "freeze":
        lock(args.keys)
    elif args.command == "cells":
        sys.stdout.buffer.write(requests(workloads(load(HERE / "reveals.json"))))
    else:
        collect(args)


if __name__ == "__main__":
    main()
