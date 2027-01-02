"""Synchronize isolated command intervals with the GPU's board-wide sensors."""

import csv
import math
import subprocess
import time
from itertools import pairwise
from threading import Thread

FIELDS = "utilization.gpu,memory.used,power.draw,clocks.current.sm"


def query(fields):
    return [
        "nvidia-smi",
        "-i",
        "0",
        "--query-gpu=" + fields,
        "--format=csv,noheader,nounits",
    ]


def board():
    fields = "name,driver_version,memory.total"
    row = subprocess.check_output(query(fields), text=True)
    values = next(csv.reader(row.splitlines(), skipinitialspace=True))
    return dict(zip(fields.split(","), values, strict=True))


def worker(args, request, timeout=240):
    before = time.monotonic_ns()
    result = subprocess.run(
        args, input=request, stdout=subprocess.PIPE, check=True, timeout=timeout
    )
    return result.stdout, time.monotonic_ns() - before


def collect(stream, raw):
    for row in stream:
        raw.append((time.time_ns(), row.strip()))


def run(args, request):
    idle = subprocess.check_output(query(FIELDS), text=True).strip()
    raw = [(time.time_ns(), idle)]
    command = ["stdbuf", "-oL", *query(FIELDS), "-lms", "100"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        listener = Thread(target=collect, args=(process.stdout, raw))
        listener.start()
        try:
            output, elapsed = worker(args, request, timeout=120)
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
            listener.join(timeout=10)
    if listener.is_alive():
        raise RuntimeError("sensor reader did not stop")
    return {"wall_ns": elapsed, "samples": raw, "result": output.decode("ascii")}


def checked_samples(record, start, stop):
    rows = []
    for t, s in record["samples"]:
        util, used, power, clock = map(float, s.split(","))
        if not 0 <= util <= 100 or not all(
            math.isfinite(x) and x >= 0 for x in (used, power, clock)
        ):
            raise ValueError("invalid telemetry")
        rows.append((t, util, used, power, clock))
    if rows[0][0] >= start or any(a[0] > b[0] for a, b in pairwise(rows)):
        raise ValueError("invalid sensor times")
    active = [r for r in rows if start <= r[0] <= stop]
    settled = [r for r in active if r[0] >= start + 10**9]
    if len(settled) < 5:
        raise ValueError("insufficient in-window samples")
    return rows[0], active, settled
