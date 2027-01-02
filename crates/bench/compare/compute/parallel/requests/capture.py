"""Commit panel keys and collect a single bounded request screen."""

import argparse
import gzip
import platform
import secrets
import subprocess
import sys
import time
from pathlib import Path

import panels as p


def observe(worker):
    return {
        "binary": p.sha(worker.read_bytes()),
        "machine": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "board": p.sensors.board(),
    }


def freeze(keys, worker):
    for path in (keys, p.HERE / "commitments.json", p.HERE / "source.sha256"):
        p.require(not path.exists(), f"already exists: {path.name}")
    identity = observe(worker.resolve(strict=True))
    p.require(
        identity["machine"] == "x86_64" and "RTX 2060" in identity["board"]["name"],
        "unexpected registration hardware",
    )
    reveals = {key: secrets.token_hex(32) for key in p.PANELS}
    p.derive(reveals)
    p.dump(keys, reveals)
    p.dump(
        p.HERE / "commitments.json",
        {
            "panels": p.commitment(reveals),
            "observed": identity,
            "declared": p.REGISTERED,
        },
    )
    with (p.HERE / "source.sha256").open("xb") as f:
        f.write(p.sources())


def measure(worker, request):
    start = time.monotonic_ns()
    try:
        run = subprocess.run(
            [worker, "paired"],
            input=request,
            stdout=subprocess.PIPE,
            timeout=p.TIMEOUT,
            check=False,
        )
        raw = run.stdout
        status = "complete" if run.returncode == 0 else "failed"
    except subprocess.TimeoutExpired as error:
        raw = error.output or b""
        status = "timeout"
    elapsed = time.monotonic_ns() - start
    if elapsed > p.TIMEOUT * 10**9:
        status = "timeout"
    return raw, status, elapsed


def collect(args):
    frozen = p.sources()
    p.checked(p.HERE / "source.sha256", frozen)
    p.require(args.record == bool(args.keys), "only the first run takes private keys")
    if args.record:
        for name in ("reveals.json", "records.sha256"):
            p.require(not (p.HERE / name).exists(), f"already exists: {name}")
    keys = p.load(args.keys or p.HERE / "reveals.json")
    request = p.requests(p.cells(keys))
    worker = args.worker.resolve(strict=True)
    identity = observe(worker)
    if args.record:
        p.require(identity == p.registration(keys), "worker or hardware changed")
    runtime = {
        **identity,
        "source": p.sha(frozen),
        "keys": p.commitment(keys),
        "run": "registered" if args.record else "repeat",
    }
    output = args.output
    output.mkdir(parents=True)
    runtime["started"] = time.time_ns()
    raw, status, runtime["elapsed"] = measure(worker, request)
    runtime["status"] = status
    runtime["finished"] = time.time_ns()
    filename = "paired.txt.gz" if status == "complete" else "partial.txt.gz"
    (output / filename).write_bytes(gzip.compress(raw, mtime=0))
    p.dump(output / "runtime.json", runtime)
    p.require(
        p.sources() == frozen and p.sha(worker.read_bytes()) == runtime["binary"],
        "source or worker changed during capture",
    )
    if args.record:
        p.dump(p.HERE / "reveals.json", keys)
        with (p.HERE / "records.sha256").open("xb") as f:
            f.write(p.listing(output, output.iterdir()))
    if status != "complete":
        raise SystemExit(f"Capture {status}. Preserved the prefix without comparisons.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    lock = cmd.add_parser("freeze")
    lock.add_argument("keys", type=Path)
    lock.add_argument("--worker", type=Path, required=True)
    cmd.add_parser("cells")
    run = cmd.add_parser("run")
    run.add_argument("worker", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--record", action="store_true")
    run.add_argument("--keys", type=Path)
    args = parser.parse_args()
    if args.command == "cells":
        sys.stdout.buffer.write(p.requests(p.cells(p.load(p.HERE / "reveals.json"))))
    elif args.command == "freeze":
        freeze(args.keys, args.worker)
    else:
        collect(args)


if __name__ == "__main__":
    main()
