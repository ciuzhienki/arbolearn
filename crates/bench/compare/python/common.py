"""Shared positions, benchmark records and measurements for the Python adapters."""

import json
import math
import os
import sys


def positions(directory, name):
    with open(os.path.join(directory, name)) as f:
        data = json.load(f)
    if not data:
        raise ValueError(f"{name} holds no position")
    return data


def optimal(position, move):
    best = max(v for _, v in position["values"])
    return any(m == move and v == best for m, v in position["values"])


def wilson(k, n):
    """The rate k / n and its 95 % Wilson score interval."""
    n = max(n, 1)
    p = k / n
    z = 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, (centre - half, centre + half)


def peak_memory():
    """The peak resident memory of this process in bytes."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("no VmHWM in /proc/self/status")


class Context:
    def __init__(self, library, version, date, machine):
        self.library, self.version = library, version
        self.date, self.machine = date, machine

    def strength(self, budget, hits, count, note=None):
        if count <= 0:
            raise ValueError("no endgames to measure")
        rate, (low, high) = wilson(hits, count)
        self.emit(
            "endgame_optimal_rate",
            budget,
            1,
            100 * rate,
            (100 * low, 100 * high),
            note=note,
            endgames=count,
        )

    def emit(
        self, metric, budget, batch, value, interval=None, note=None, endgames=None
    ):
        record = {
            "library": self.library,
            "metric": metric,
            "budget": budget,
            "batch": batch,
            "value": value,
            "interval": list(interval) if interval else None,
            "version": self.version,
            "commit": "pypi",
            "dirty": False,
            "date": self.date,
            "machine": self.machine,
        }
        if harness := os.environ.get("ARBOLEARN_BENCH_HARNESS"):
            record["harness"] = harness
        if note:
            record["note"] = note
        if endgames is not None:
            record["endgames"] = endgames
        print(
            f"{self.library} {metric} {budget} x{batch}: {value:.1f}", file=sys.stderr
        )
        print(json.dumps(record), flush=True)
