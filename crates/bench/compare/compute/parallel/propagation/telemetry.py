"""Summarize hardware samples without assigning device-wide counters to one kernel."""

import json
import math
import re
from itertools import pairwise
from statistics import fmean, median

from jobs import ROUNDS, require


def complete(path):
    text = path.read_text()
    rows = text.splitlines()
    # nvidia-smi can be stopped in the middle of the last line.
    if not text.endswith("\n"):
        rows = rows[:-1]
    require(len(rows) > 1, f"incomplete telemetry in {path.name}")
    return rows, int(not text.endswith("\n"))


def describe(name, values):
    require(values and all(math.isfinite(v) and v >= 0 for v in values), name)
    return name, len(values), min(values), median(values), fmean(values), max(values)


def read(records, repeated):
    meta = json.loads((records / "run.json").read_text())
    require(
        re.fullmatch("[a-f0-9]{64}", meta["binary"])
        and meta["gpu"]
        and meta["rounds"] == ROUNDS
        and meta["interval_ms"] == 250
        and meta["main_ns"] > 0
        and bool(repeated) == ("diagnostic_ns" in meta)
        and len(meta["cold_process_ns"]) == 16
        and all(t > 0 for t in meta["cold_process_ns"]),
        "missing run provenance",
    )
    summary = [
        describe("main_seconds", [meta["main_ns"] / 1e9]),
        describe("cold_process_ms", [t / 1e6 for t in meta["cold_process_ns"]]),
    ]
    if repeated:
        require(meta["diagnostic_ns"] > 0, "missing diagnostic time")
        summary.append(describe("diagnostic_seconds", [meta["diagnostic_ns"] / 1e9]))
    gpu, dropped = complete(records / "gpu.csv")
    summary.append(describe("dropped_gpu_tail", [dropped]))
    require(
        meta["fields"]
        == "timestamp,pstate,utilization.gpu,clocks.sm,temperature.gpu,power.draw,memory.used",
        "unexpected telemetry columns",
    )
    cols = list(zip(*(r.split(",") for r in gpu), strict=True))
    require(len(cols) == 7, "wrong telemetry shape")
    names = ("gpu_percent", "clock_mhz", "temperature_c", "watts", "memory_mib")
    for name, col in zip(names, cols[2:], strict=True):
        present = [float(x) for x in col if x.strip() != "[N/A]"]
        if name == "gpu_percent":
            require(all(v <= 100 for v in present), "GPU counters")
        if present:
            summary.append(describe(name, present))
        if len(col) > len(present):
            summary.append(describe(f"missing_{name}", [len(col) - len(present)]))
    cpu = records / "cpu.tsv"
    if "image" in meta:
        require("L4" in meta["gpu"], "unexpected supplementary device")
    else:
        host, tail = complete(cpu)
        require(not tail, "partial CPU telemetry")
        rows = [line.split("\t") for line in host]
        require(
            all(len(r) == 3 + len(meta["cpus"]) for r in rows), "missing CPU columns"
        )
        stamps = [int(r[0]) for r in rows]
        require(
            all(b > a for a, b in pairwise(stamps)),
            "clock went backwards",
        )
        total, idle = [int(rows[-1][i]) - int(rows[0][i]) for i in (1, 2)]
        require(0 <= idle <= total and total > 0, "invalid CPU counters")
        summary.append(describe("machine_busy_percent", [100 * (total - idle) / total]))
        clocks = [int(x) / 1000 for row in rows for x in row[3:] if x != "-"]
        if clocks:
            summary.append(describe("host_clock_mhz", clocks))
    return meta, summary
