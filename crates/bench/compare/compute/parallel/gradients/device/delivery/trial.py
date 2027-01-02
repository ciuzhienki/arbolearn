"""Check the direct layout builder on a CPU or record the hardware comparison."""
# usage: trial.py --library FILE [--validation FILE] [--records NEW_DIR]

import argparse
import ctypes as ct
import json
import os
from contextlib import ExitStack
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns as clock

from service import (
    HERE,
    METHODS,
    PATHS,
    Accelerator,
    Host,
    PacketSet,
    capture,
    generated,
    library,
    require,
    source,
)


def sources():
    path = HERE / "sources.sha256"
    for line in path.read_text().splitlines():
        digest, name = line.split("  ")
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    return [sha256(path.read_bytes()).hexdigest(), capture.sources()]


def check(worker):
    build = worker.call(0, False)
    for path in (1, 2):
        worker.call(path, False)
    return [build, *(worker.call(path) for path in range(4))]


def exercise(packet, fn, table, gpu, index=None):
    row = packet.data
    methods = METHODS if packet.batch.count > 1 else ("one", "gpu")
    begin = clock()
    workers = {k: Host(packet, table, fn, k) for k in methods if k != "gpu"}
    row["host_setup_ns"] = clock() - begin
    with Accelerator(gpu) as device:
        begin = clock()
        device.setup(packet, table)
        row["device_setup_ns"] = clock() - begin
        row["allocated"] = device.allocated
        workers["gpu"] = device
        row["first_ns"] = {name: check(worker) for name, worker in workers.items()}
        if index is None:
            return
        records = row["times"] = []
        for k, order in enumerate(permutations(methods)):
            for method in order:
                for j in range(4):
                    path = (j + index + k) % 4
                    trace = workers[method].call(path, timed=True)
                    records.append([k, method, PATHS[path], trace])


def main(args):
    if args.records:
        args.records.mkdir()
    allowed = len(os.sched_getaffinity(0))
    quad, tensors = capture.quadrature(True), {}
    processor = capture.cpu_info(args.library, True)
    placements = ct.CDLL(str(args.library.resolve())).placements()
    if args.records:
        require(allowed == placements == 4, "provide four logical CPUs")
    fn = library(args.library)
    meta = {
        "sources": sources(),
        "validation": sha256(args.validation.read_bytes()).hexdigest()
        if args.validation
        else None,
        "cpu": processor,
        "allowed": allowed,
        "placements": placements,
        "omp": {
            s: os.getenv("OMP_" + s)
            for s in ("PLACES", "PROC_BIND", "WAIT_POLICY", "DYNAMIC", "NUM_THREADS")
        },
        "quad": sha256(quad).hexdigest(),
    }
    probes = []
    for name, rows in capture.checks(args.validation, True):
        packet = PacketSet(name, rows, tensors)
        for method in ("one", "four", "sim"):
            check(Host(packet, quad, fn, method))
        print(name, packet.data["input"], flush=True)
        probes.append(packet)
    if not args.records:
        print("CPU checks passed", meta)
        return
    trials = []
    for index in range(9, 13):
        rows, duration = generated(index)
        for b in (1, 256) if index % 2 == 0 else (256, 1):
            packet = PacketSet(f"{index}-{b}", rows[:b], tensors)
            packet.data["draw_ns"] = sum(duration[:b])
            trials.append((index, packet))
    with capture.telemetry(args.records / "sensors.csv"), ExitStack() as stack:
        start = clock()
        gpu = capture.Device(stack, source())
        meta["startup_ns"] = clock() - start
        for packet in probes:
            exercise(packet, fn, quad, gpu)
        for index, packet in trials:
            exercise(packet, fn, quad, gpu, index)
        meta["device"] = gpu.info
    meta["checks"] = [r.data for r in probes]
    meta["trials"] = [r.data for _, r in trials]
    meta["tensors"] = {key: len(v) for key, v in tensors.items()}
    with (args.records / "outputs.bin").open("xb") as file:
        for key in sorted(tensors):
            file.write(tensors[key])
    with (args.records / "session.json").open("x") as file:
        print(json.dumps(meta, sort_keys=True, allow_nan=False), file=file)
    print(meta["device"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description=__doc__,
        usage="trial.py --library FILE [--validation FILE] [--records NEW_DIR]",
    )
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--validation", type=Path)
    cli.add_argument("--records", type=Path)
    main(cli.parse_args())
