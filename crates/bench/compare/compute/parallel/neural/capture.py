"""Lock the network, acquire fresh clocks and sample the board in isolated runs."""

import argparse
import gzip
import json
import platform
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread

from inputs import (
    HERE,
    PANELS,
    cells,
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
)
from inputs import sensors as monitor


def lock(keys, training):
    dump(keys, {p: secrets.token_hex(32) for p in PANELS})
    proof = commitment(load(keys))
    weights = sha((training / "stations.f32").read_bytes())
    dump(HERE / "commitments.json", {"panels": proof, "weights": weights})
    with (HERE / "source.sha256").open("xb") as f:
        f.write(sources())


def profile(args, request):
    sample = subprocess.check_output(monitor.query(monitor.FIELDS), text=True).strip()
    readings = [(time.time_ns(), sample)]
    poll = [*monitor.query(monitor.FIELDS), "-lms", "100"]
    with subprocess.Popen(poll, stdout=subprocess.PIPE, text=True) as sensor:
        listener = Thread(target=monitor.collect, args=(sensor.stdout, readings))
        listener.start()
        try:
            raw, elapsed = monitor.worker(args, request, timeout=120)
        finally:
            sensor.terminate()
            try:
                sensor.wait(timeout=5)
            except subprocess.TimeoutExpired:
                sensor.kill()
            listener.join(timeout=10)
    require(not listener.is_alive(), "sensor thread did not finish")
    return {"wall_ns": elapsed, "samples": readings, "result": raw.decode("ascii")}


def collect(args):
    frozen = sources()
    checked(HERE / "source.sha256", frozen)
    binary = args.worker.resolve(strict=True)
    require(
        args.record == bool(args.keys), "the initial record needs the committed keys"
    )
    reveals = load(args.keys or HERE / "reveals.json")
    panels = cells(reveals)
    folder = args.output
    folder.mkdir(parents=True)
    for name in ("stations.f32", "training.tsv"):
        shutil.copyfile(args.training / name, folder / name)
    weights = folder / "stations.f32"
    expected = load(HERE / "commitments.json")["weights"]
    require(sha(weights.read_bytes()) == expected, "incorrect model")
    runtime = {
        "binary": sha(binary.read_bytes()),
        "source": sha(frozen),
        "keys": commitment(reveals),
        "weights": expected,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "system": platform.system(),
        "board": monitor.board(),
        "started": time.time_ns(),
    }
    raw, runtime["elapsed"] = monitor.worker(
        [binary, weights, "paired"], requests(panels), timeout=600
    )
    (folder / "paired.txt.gz").write_bytes(gzip.compress(raw, mtime=0))
    results = []
    for key, mode in profiles(reveals):
        result = profile([binary, weights, mode], line(key, panels[key]))
        results.append(result)
    (folder / "sensors.json.gz").write_bytes(
        gzip.compress(
            json.dumps(results, sort_keys=True, allow_nan=False).encode(), mtime=0
        )
    )
    require(
        sources() == frozen
        and sha(binary.read_bytes()) == runtime["binary"]
        and sha(weights.read_bytes()) == expected,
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
    freeze = cmd.add_parser("freeze")
    freeze.add_argument("keys", type=Path)
    freeze.add_argument("training", type=Path)
    run = cmd.add_parser("run")
    run.add_argument("worker", type=Path)
    run.add_argument("training", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--record", action="store_true")
    run.add_argument("--keys", type=Path)
    cmd.add_parser("cells")
    args = parser.parse_args()
    if args.command == "freeze":
        lock(args.keys, args.training)
    elif args.command == "cells":
        sys.stdout.buffer.write(requests(cells(load(HERE / "reveals.json"))))
    else:
        collect(args)


if __name__ == "__main__":
    main()
