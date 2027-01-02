"""Freeze both panels before timing the paired workers on one CUDA device."""

import argparse
import gzip
import platform
import secrets
import sys
import time
from pathlib import Path

from panels import (
    ARMS,
    HERE,
    PANELS,
    board,
    cells,
    checked,
    commitment,
    dump,
    listing,
    load,
    requests,
    require,
    sha,
    sources,
    worker,
)


def lock(keys):
    dump(keys, {p: secrets.token_hex(32) for p in PANELS})
    dump(HERE / "commitments.json", commitment(load(keys)))
    with (HERE / "source.sha256").open("xb") as f:
        f.write(sources())


def acquire(args):
    frozen = sources()
    checked(HERE / "source.sha256", frozen)
    require(args.record == bool(args.keys), "initial capture needs committed keys")
    reveals = load(args.keys or HERE / "reveals.json")
    folder = args.output
    binaries = [args.ab.resolve(strict=True), args.aa.resolve(strict=True)]
    ids = [sha(p.read_bytes()) for p in binaries]
    require(len(set(ids)) == 2, "require two separate builds")
    folder.mkdir(parents=True)
    runtime = {
        "source": sha(frozen),
        "binaries": dict(zip(ARMS, ids, strict=True)),
        "commitment": commitment(reveals),
        "board": board(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "started": time.time_ns(),
    }
    for arm, binary in zip(ARMS, binaries, strict=True):
        payload = requests(cells(reveals, arm))
        raw, runtime[arm] = worker([binary], payload, timeout=900)
        (folder / (arm + ".txt.gz")).write_bytes(gzip.compress(raw, mtime=0))
    require(
        frozen == sources() and ids == [sha(p.read_bytes()) for p in binaries],
        "source or worker changed",
    )
    runtime["finished"] = time.time_ns()
    dump(folder / "runtime.json", runtime)
    if args.record:
        dump(HERE / "reveals.json", reveals)
        with (HERE / "records.sha256").open("xb") as f:
            f.write(listing(folder, folder.iterdir()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="cmd", required=True)
    cmd.add_parser("freeze").add_argument("keys", type=Path)
    cmd.add_parser("cells").add_argument("arm", choices=ARMS)
    run = cmd.add_parser("run")
    for path in (*ARMS, "output"):
        run.add_argument(path, type=Path)
    run.add_argument("--keys", type=Path)
    run.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.cmd == "freeze":
        lock(args.keys)
    elif args.cmd == "cells":
        sys.stdout.buffer.write(requests(cells(load(HERE / "reveals.json"), args.arm)))
    else:
        acquire(args)


if __name__ == "__main__":
    main()
