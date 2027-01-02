"""Collect paired timings first, then measure sustained device use in isolated processes."""

import argparse
import gzip
import json
import platform
import secrets
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread

import panels as p


def freeze(keys):
    for path in (keys, p.HERE / "commitments.json", p.HERE / "source.sha256"):
        p.require(not path.exists(), f"already exists: {path.name}")
    reveals = {key: secrets.token_hex(32) for key in p.PANELS}
    p.derive(reveals)
    p.dump(keys, reveals)
    p.dump(
        p.HERE / "commitments.json",
        {"panels": p.commitment(reveals), "weights": p.weights()},
    )
    with (p.HERE / "source.sha256").open("xb") as f:
        f.write(p.sources())


def profile(args, request):
    sample = subprocess.check_output(
        p.sensors.query(p.sensors.FIELDS), text=True
    ).strip()
    readings = [(time.time_ns(), sample)]
    poll = [*p.sensors.query(p.sensors.FIELDS), "-lms", "100"]
    with subprocess.Popen(poll, stdout=subprocess.PIPE, text=True) as sensor:
        listener = Thread(target=p.sensors.collect, args=(sensor.stdout, readings))
        listener.start()
        try:
            raw, elapsed = p.sensors.worker(args, request, timeout=120)
        finally:
            sensor.terminate()
            try:
                sensor.wait(timeout=5)
            except subprocess.TimeoutExpired:
                sensor.kill()
            listener.join(timeout=10)
    p.require(not listener.is_alive(), "sensor thread did not finish")
    return {"wall_ns": elapsed, "samples": readings, "result": raw.decode("ascii")}


def collect(args):
    frozen = p.sources()
    p.checked(p.HERE / "source.sha256", frozen)
    p.require(
        args.record == bool(args.keys),
        "only the registered capture takes unrevealed keys",
    )
    if args.record:
        for name in ("reveals.json", "records.sha256"):
            p.require(not (p.HERE / name).exists(), f"already exists: {name}")
    keys = p.load(args.keys or p.HERE / "reveals.json")
    cases = p.cells(keys)
    worker = args.worker.resolve(strict=True)
    model = args.model.resolve(strict=True)
    expected = p.weights()
    p.require(p.sha(model.read_bytes()) == expected, "incorrect value network")
    output = args.output
    output.mkdir(parents=True)
    runtime = {
        "binary": p.sha(worker.read_bytes()),
        "source": p.sha(frozen),
        "keys": p.commitment(keys),
        "weights": expected,
        "machine": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "board": p.sensors.board(),
        "started": time.time_ns(),
    }
    raw, runtime["elapsed"] = p.sensors.worker(
        [worker, model, "paired"], p.requests(cases), timeout=900
    )
    (output / "paired.txt.gz").write_bytes(gzip.compress(raw, mtime=0))
    runs = [
        profile([worker, model, method], p.line(key, cases[key]))
        for key, method in p.profiles(keys)
    ]
    blob = json.dumps(runs, sort_keys=True, allow_nan=False).encode("ascii")
    (output / "sensors.json.gz").write_bytes(gzip.compress(blob, mtime=0))
    runtime["finished"] = time.time_ns()
    p.require(
        p.sources() == frozen
        and p.sha(worker.read_bytes()) == runtime["binary"]
        and p.sha(model.read_bytes()) == expected,
        "source, worker or model changed during capture",
    )
    p.dump(output / "runtime.json", runtime)
    if args.record:
        p.dump(p.HERE / "reveals.json", keys)
        with (p.HERE / "records.sha256").open("xb") as f:
            f.write(p.listing(output, output.iterdir()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    cmd.add_parser("freeze").add_argument("keys", type=Path)
    cmd.add_parser("cells")
    run = cmd.add_parser("run")
    run.add_argument("worker", type=Path)
    run.add_argument("model", type=Path, help="Path to the frozen stations.f32 file")
    run.add_argument("output", type=Path)
    run.add_argument("--record", action="store_true")
    run.add_argument("--keys", type=Path)
    args = parser.parse_args()
    if args.command == "cells":
        sys.stdout.buffer.write(p.requests(p.cells(p.load(p.HERE / "reveals.json"))))
    elif args.command == "freeze":
        freeze(args.keys)
    else:
        collect(args)


if __name__ == "__main__":
    main()
