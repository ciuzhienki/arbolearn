"""Check the CTA on the host, then optionally collect the resident CUDA comparison."""
# usage: capture.py cpu|gpu --library FILE [--pooled] [--validation FILE] [--records DIR]

import argparse
import ctypes as ct
import json
import os
import platform
import random
import sys
from contextlib import ExitStack
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns as clock

from native import MODES, Batch, bind, compare, library
from packets import (
    HERE,
    boundaries,
    page,
    quadrature,
    reference,
    require,
    stress,
    synthetic,
    validation,
)

sys.path.insert(0, str(HERE.parents[1] / "blocks" / "kernel"))

from runtime import Allocations, Device
from samples import complete, telemetry, times

PATHS = ("target", "step", "transfer")


def sources():
    inventory = HERE / "sources.sha256"
    for line in inventory.read_text().splitlines():
        expected, name = line.split("  ")
        require(sha256((HERE / name).read_bytes()).hexdigest() == expected, name)
    return sha256(inventory.read_bytes()).hexdigest()


def cpu_info(path, pooled):
    lib = ct.CDLL(str(path.resolve()))
    require(lib.pooled() == int(pooled), "wrong host layout")
    lib.compiler.restype = ct.c_char_p
    model = platform.processor()
    if platform.machine() == "x86_64":
        lib.processor.restype = ct.c_char_p
        model = lib.processor().decode().strip()
    return {
        "architecture": platform.machine(),
        "model": model,
        "python": platform.python_version(),
        "compiler": lib.compiler().decode(),
        "binary": sha256(path.read_bytes()).hexdigest(),
        "cpus": len(os.sched_getaffinity(0)),
        "nice": os.nice(0),
    }


def checks(path, pooled=False):
    if pooled:
        yield "boundary", list(boundaries())
    rng = random.Random(113827)
    yield "stress", stress()
    yield "partial", [synthetic(rng, i) for i in range(33)]
    if path:
        rows = [validation(json.loads(line)) for line in path.read_bytes().splitlines()]
        require(len(rows) == 48, "validation packet count")
        yield "validation", rows


def measure_cpu(cmd, out, poison):
    fn, args = cmd
    start = clock()
    fn(*args)
    warm = clock() - start
    key = sha256(out).hexdigest()
    out[:] = poison
    wall = []
    for _ in range(5):
        start = clock()
        fn(*args)
        wall.append(clock() - start)
    require(sha256(out).hexdigest() == key, "CPU change")
    out[:] = poison
    start = clock()
    for _ in range(3):
        fn(*args)
    group = clock() - start
    require(sha256(out).hexdigest() == key, "CPU group change")
    return {"warm_ns": warm, "wall_ns": wall, "group_ns": group}


class Request:
    def __init__(self, name, packets, tensors, pooled=False):
        self.batch = b = Batch(packets, pooled)
        self.truth = [reference(r) for r in packets]
        self.tensors = tensors
        self.record = {
            "name": name,
            "inputs": b.describe(),
            "setup_ns": b.setup_ns,
            "fallback_ns": b.fallback_ns,
            "answers": {},
        }

    def keep(self, method, path, out):
        digest = sha256(out).hexdigest()
        key = method + ("_target" if path == "target" else "_step")
        entries = self.record["answers"]
        if key not in entries:
            compare(self.batch, self.truth, out, path != "target")
            entries[key] = digest
            if digest not in self.tensors:
                self.tensors[digest] = out.tobytes()
        require(entries[key] == digest, "repeat output changed")
        return digest

    def host(self, lib, quad, timed):
        timings = {}
        for mode in [None] if timed else [None, *MODES]:
            for path in PATHS[:2]:
                out = self.batch.poison()
                cmd = bind(lib, self.batch, quad, out, path == "step", mode)
                if timed:
                    timings[path] = measure_cpu(cmd, out, self.batch.poison())
                else:
                    cmd[0](*cmd[1])
                self.keep(f"sim_{mode}" if mode else "host", path, out)
        if timed:
            self.record["host"] = timings
        require(self.batch.describe() == self.record["inputs"], "host input changed")


class Resident(Allocations):
    def prepare(self, req, quad):
        self.req = req
        b = req.batch
        self.out, self.blank = b.poison(), b.poison()
        for name, data in (("in", b.data), ("quad", quad), ("out", self.out)):
            self.allocate(name, len(data))
        self.up = self.bind_copy("in", b.data, upload=True)
        self.down = self.bind_copy("out", self.out)
        self.clear = self.bind_copy("out", self.blank, upload=True)
        self.solve = {}
        for mode in MODES:
            row = mode == "row"
            shape = (
                "ticket_" + mode,
                (b.count + 31) // 32 if row else b.count,
                32 if row else 128,
                0,
            )
            self.solve[mode] = self.bind_kernel(
                shape, ["in", "quad", "out"], [b.count] if row else []
            )
        self.step = self.bind_kernel(
            ("ticket_step", b.count, 128, 0), ["in", "out"], []
        )
        complete(
            self.gpu, [self.bind_copy("quad", quad, upload=True), self.up, self.clear]
        )

    def reset(self):
        self.out[:] = self.blank
        complete(self.gpu, [self.clear])

    def execute(self, mode, path, timed):
        transfer = path == "transfer"
        ops = [self.solve[mode]]
        if path != "target":
            ops.append(self.step)
        if transfer:
            ops = [self.up, *ops, self.down]

        def capture():
            if not transfer:
                complete(self.gpu, [self.down])
            return sha256(self.out).hexdigest()

        if timed:
            trace = times(self.gpu, ops, self.reset, capture)
            require(capture() == trace["warm_digest"], "group output")
        else:
            self.reset()
            complete(self.gpu, ops)
            capture()
            trace = {}
        self.req.keep(mode, path, self.out)
        return trace

    def inspect(self, quad):
        for name, expected in (("in", self.req.batch.data), ("quad", quad)):
            back = expected[:]
            complete(self.gpu, [self.bind_copy(name, back)])
            require(back.tobytes() == expected.tobytes(), "changed input")


def copies(gpu, command):
    complete(gpu, [command])
    result = []
    for _ in range(5):
        start = clock()
        complete(gpu, [command])
        result.append(clock() - start)
    return result


def run(gpu, req, quad, timed):
    memory = {"before": gpu.memory()}
    with Resident(gpu) as worker:
        start = clock()
        worker.prepare(req, quad)
        memory.update(
            allocated=worker.allocated, active=gpu.memory(), setup_ns=clock() - start
        )
        if timed:
            req.record["copies"] = {
                "up_ns": copies(gpu, worker.up),
                "down_ns": copies(gpu, worker.down),
            }
            trace = req.record["times"] = []
            for k, order in enumerate(permutations(MODES)):
                offset = k % len(PATHS)
                for mode in order:
                    for path in PATHS[offset:] + PATHS[:offset]:
                        t = worker.execute(mode, path, True)
                        trace.append([k, mode, path, t])
        else:
            for mode in MODES:
                for path in PATHS:
                    worker.execute(mode, path, False)
        worker.inspect(quad)
    memory["after"] = gpu.memory()
    req.record["memory"] = memory


def source(pooled):
    return (b"#define POOLED_TICKETS\n" if pooled else b"") + (
        HERE / "target.cu"
    ).read_bytes()


def schedule(pooled):
    for index in (2, 4, 6, 7, 8) if pooled else range(6):
        rows = page(index)
        for b in (256,) if pooled else ((1, 256) if index % 2 == 0 else (256, 1)):
            yield index, rows[:b]


def collect(args):
    out = args.records
    if out:
        out.mkdir()
    quad, tensors = quadrature(args.pooled), {}
    meta = {
        "sources": sources(),
        "quad": sha256(quad).hexdigest(),
        "pooled": args.pooled,
        "cpu": cpu_info(args.library, args.pooled),
        "validation": sha256(args.validation.read_bytes()).hexdigest()
        if args.validation
        else None,
    }
    lib = library(args.library)
    probes = [
        Request(k, rows, tensors, args.pooled)
        for k, rows in checks(args.validation, args.pooled)
    ]
    for request in probes:
        request.host(lib, quad, False)
        print(request.record["name"], request.record["inputs"], flush=True)
    if not out:
        print("Offline checks passed", meta)
        return
    trials = []
    for index, rows in schedule(args.pooled):
        request = Request(f"{index}-{len(rows)}", rows, tensors, args.pooled)
        request.host(lib, quad, True)
        trials.append(request)
    with telemetry(out / "sensors.csv"), ExitStack() as stack:
        start = clock()
        gpu = Device(stack, source(args.pooled))
        meta["device_ns"] = clock() - start
        meta["device"] = gpu.info
        for request in probes:
            run(gpu, request, quad, False)
        for request in trials:
            run(gpu, request, quad, True)
    meta["probes"] = [x.record for x in probes]
    meta["trials"] = [x.record for x in trials]
    meta["tensors"] = {key: len(value) for key, value in tensors.items()}
    with (out / "outputs.bin").open("xb") as f:
        for key in sorted(tensors):
            f.write(tensors[key])
    with (out / "session.json").open("x") as f:
        print(json.dumps(meta, sort_keys=True, allow_nan=False), file=f)
    print(gpu.info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description=__doc__,
        usage="capture.py cpu|gpu --library FILE [--pooled] [--validation FILE] [--records DIR]",
    )
    cli.add_argument("mode", choices=("cpu", "gpu"))
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--pooled", action="store_true")
    cli.add_argument("--validation", type=Path)
    cli.add_argument("--records", type=Path)
    args = cli.parse_args()
    if (args.records is not None) != (args.mode == "gpu"):
        cli.error("give a fresh records directory for GPU mode only")
    collect(args)
