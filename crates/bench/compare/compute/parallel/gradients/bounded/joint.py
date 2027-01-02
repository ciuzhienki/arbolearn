"""Run the same joint backup block on the CPU simulator or on CUDA."""

import argparse
import ctypes as ct
import json
import math
import sys
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as clock

from label import HERE, anchor

sys.path.insert(0, str(HERE.parent / "device"))

# isort: split
from capture import Request, Resident, source, sources
from native import compare
from packets import (
    HIGH,
    LOW,
    UNIT,
    boundaries,
    fixture,
    page,
    quadrature,
    require,
    stress,
    validation,
)
from runtime import Device
from samples import telemetry

GROUPS = ("validation", "a0", "a1", "b0", "b1")
METHODS = ("warp", "joint")
PAGES = range(13, 17)


def code():
    return source(True) + b"\n" + (HERE / "anchor.cu").read_bytes()


def groups(inputs):
    extra = fixture((1, 1), ((0,) * 27, (1,), (1,), (1,)), {0: -UNIT, 1: UNIT})
    yield "edge", [*boundaries(), *stress(), extra], None
    if inputs:
        for name in GROUPS:
            packets = [
                validation(json.loads(line))
                for line in (inputs / (name + ".jsonl")).read_bytes().splitlines()
            ]
            require(len(packets) == 48, "real inputs")
            yield name, packets, None
    for index in PAGES:
        rows = page(index)
        for size in (1, 256) if index % 2 else (256, 1):
            yield f"{index}-{size}", rows[:size], index


def expected(packet, original):
    paid = packet.answers
    p = anchor(
        packet.prior, LOW, HIGH, packet.lists, {i: m for i, (m, _) in paid.items()}
    )
    v = math.fsum(w * (paid[i][1] / UNIT) for i, w in p.items()) / math.fsum(p.values())
    require(-1 <= v <= 1, "host range")
    _, start = packet.student()
    return (original[0][:-1] + [v], original[1][:-1] + [start + (v - start) / 16])


class Joint(Request):
    def __init__(self, name, packets, tensors, index):
        super().__init__(name, packets, tensors, True)
        self.index = index
        self.bounded = [
            expected(p, t) for p, t in zip(packets, self.truth, strict=True)
        ]
        for j in self.batch.host:
            self.batch.host[j] = self.bounded[j]
        if name == "edge":
            require(
                self.truth[-1][0][-1] < -1 and self.batch.host.keys() == {2}, "stress"
            )
        else:
            require(not self.batch.host, "unexpected overflow")

    def check(self, mode, path, out):
        train = path == "step"
        joint = mode == "joint"
        errors = compare(self.batch, self.bounded if joint else self.truth, out, train)
        if joint:
            require(
                all(-1 <= row[-1] <= 1 for row in self.batch.unpack(out, train)),
                "device range",
            )
        return errors

    def keep(self, mode, path, out):
        key = mode + "_" + path
        digest = sha256(out).hexdigest()
        entries = self.record["answers"]
        if key not in entries:
            self.check(mode, path, out)
            entries[key] = digest
            self.tensors.setdefault(digest, out.tobytes())
        require(entries[key] == digest, "changed output")

    def simulate(self, library, quad):
        for path in ("target", "step"):
            out = self.batch.poison()
            args = [
                (ct.c_double * len(v)).from_buffer(v)
                for v in (self.batch.data, quad, out)
            ]
            library(*args, self.batch.count, int(path == "step"))
            self.check("joint", path, out)

    def orders(self):
        if self.index is None:
            return
        for j in range(4):
            yield METHODS if (self.index + j) % 2 == 0 else METHODS[::-1]

    def execute(self, gpu, quad):
        with Resident(gpu) as worker:
            worker.prepare(self, quad)
            worker.solve["joint"] = worker.bind_kernel(
                ("ticket_joint", self.batch.count, 128, 0), ["in", "quad", "out"], []
            )
            self.record["bytes"] = worker.allocated
            self.record["times"] = timings = []
            worker.execute("joint", "target", False)
            if self.index is None:
                worker.execute("joint", "step", False)
            for order in self.orders():
                for name in order:
                    timings.append([name, worker.execute(name, "step", True)])
            worker.inspect(quad)


def main(inputs, library, records):
    quad = quadrature(True)
    host = ct.CDLL(str(library.resolve())).simulate
    host.restype = None
    host.argtypes = [ct.POINTER(ct.c_double)] * 3 + [ct.c_int] * 2
    tensors = {}
    jobs = []
    start = clock()
    for name, packets, index in groups(inputs):
        job = Joint(name, packets, tensors, index)
        job.simulate(host, quad)
        jobs.append(job)
    print("CPU block checks", len(jobs), flush=True)
    if not records:
        return
    require(inputs is not None, "hardware checks require the served inputs")
    records.mkdir(parents=True)
    info = {
        "sources": sources(),
        "quad": sha256(quad).hexdigest(),
        "host": sha256(library.read_bytes()).hexdigest(),
        "prepare_ns": clock() - start,
    }
    with telemetry(records / "sensors.csv"), ExitStack() as stack:
        start = clock()
        gpu = Device(stack, code())
        info["device_ns"] = clock() - start
        info["device"] = gpu.info
        for job in jobs:
            job.execute(gpu, quad)
    info["jobs"] = [job.record for job in jobs]
    info["sizes"] = {k: len(v) for k, v in tensors.items()}
    with (records / "outputs.bin").open("xb") as out:
        for name in sorted(tensors):
            out.write(tensors[name])
    with (records / "session.json").open("x") as out:
        print(json.dumps(info, sort_keys=True, allow_nan=False), file=out)
    print("GPU checks", len(jobs), gpu.info["device"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path)
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--records", type=Path, help="also run CUDA in a fresh directory")
    args = cli.parse_args()
    main(args.inputs, args.library, args.records)
