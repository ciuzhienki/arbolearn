"""One follow-up on fresh pages. Keep the original joint collector intact."""

import argparse
import ctypes as ct
import json
from contextlib import ExitStack
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import perf_counter_ns as clock

from joint import (
    GROUPS,
    HERE,
    Device,
    Joint,
    page,
    quadrature,
    source,
    sources,
    telemetry,
)
from joint import groups as initial


def code():
    return source(True) + b"\n" + (HERE / "shared.cu").read_bytes()


def groups(inputs):
    yield from islice(initial(inputs), 1 + len(GROUPS) if inputs else 1)
    for index in range(17, 21):
        rows = page(index)
        for size in (1, 256) if index % 2 else (256, 1):
            yield f"{index}-{size}", rows[:size], index


def main(inputs, library, records):
    quad = quadrature(True)
    host = ct.CDLL(str(library.resolve())).simulate
    host.restype = None
    host.argtypes = [ct.POINTER(ct.c_double)] * 3 + [ct.c_int] * 2
    tensors = {}
    jobs = []
    start = clock()
    for name, rows, index in groups(inputs):
        job = Joint(name, rows, tensors, index)
        job.simulate(host, quad)
        jobs.append(job)
    print("updated block checks", len(jobs), flush=True)
    if not records:
        return
    if inputs is None:
        raise ValueError("hardware checks require the served inputs")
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
