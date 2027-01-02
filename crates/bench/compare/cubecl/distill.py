"""Reduce complete paired distillation logs to CSV without dropping slow blocks."""

import argparse
import calendar
import csv
import json
import math
import sys
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from control_profiling import ThreadSample, time_by_thread


def clocks(path):
    """UTC nvidia-smi timestamps have millisecond resolution."""
    readings = []
    if path:
        with path.open() as source:
            for text, _, mhz, memory in csv.reader(source):
                dt = datetime.strptime(text, "%Y/%m/%d %H:%M:%S.%f")
                ns = calendar.timegm(dt.timetuple()) * 10**9 + dt.microsecond * 1000
                readings.append((ns, int(mhz), int(memory)))
        if any(a[0] >= b[0] for a, b in pairwise(readings)):
            raise ValueError("expected one device in timestamp order")
    return readings


def schedule(sample):
    return {
        t["tid"]: ThreadSample(
            t["name"],
            t["cpu_ns"],
            t["wait_ns"],
            t["slices"],
            t["started"],
            t["processor"],
        )
        for t in sample["threads"] or []
    }


def counter_delta(before, after, name):
    a, b = ((sample["cgroup"] or {}).get(name) for sample in (before, after))
    if a is not None and b is not None and b >= a:
        return b - a
    return None


def difference(left, right):
    errors = []
    for g, e in zip(left, right, strict=True):
        if not (
            math.isfinite(g) and math.isfinite(e) and abs(g - e) <= 2e-5 * (1 + abs(e))
        ):
            raise ValueError("trajectory diverged")
        errors.append(abs(g - e))
    return max(errors)


def metrics(block, rows, readings):
    before, after = block["before"], block["after"]
    threads = time_by_thread(schedule(before), schedule(after))
    cpu = sum(t["cpu_ms"] for t in threads)
    wait = sum(t["runnable_ms"] for t in threads)
    usage = counter_delta(before, after, "usage_usec")
    fits = block["fits"]
    if len(fits) != 64:
        raise ValueError("expected 64 calls in each block")
    last = before["end_ns"]
    for f in fits:
        if not last <= f["start_ns"] <= f["stop_ns"] or f["ns"] <= 0:
            raise ValueError("invalid fit interval")
        last = f["stop_ns"]
    if last > after["begin_ns"]:
        raise ValueError("scheduler scan inside fit")
    ns = [f["ns"] for f in fits]
    window = [
        (mhz, mib) for t, mhz, mib in readings if fits[0]["start_ns"] <= t <= last
    ]
    mhz = [v for v, _ in window]
    return {
        "p50_ms": median(ns) / 1e6,
        "p95_ms": sorted(ns)[math.ceil(len(ns) * 0.95) - 1] / 1e6,
        "rows_s": rows * len(ns) * 1e9 / sum(ns),
        "cpu_ms": cpu if threads else None,
        "wait_share": wait / (cpu + wait) if threads else None,
        "cgroup_cpu_ratio": usage / 1000 / cpu if cpu and usage is not None else None,
        "throttled": counter_delta(before, after, "nr_throttled"),
        "sm_n": len(mhz),
        "sm_mhz": median(mhz) if mhz else None,
        "sm_min": min(mhz, default=None),
        "sm_max": max(mhz, default=None),
        "memory_mib": median(m for _, m in window) if window else None,
    }


def pairs(path, readings):
    lines = path.read_text().splitlines()
    if sum("test result: ok. 1 passed" in s for s in lines) != 1:
        raise ValueError(f"expected one successful test in {path}")
    blocks = [
        json.loads(s.removeprefix("ppo_block "))
        for s in lines
        if s.startswith("ppo_block ")
    ]
    (check,) = (
        json.loads(s.removeprefix("ppo_check "))
        for s in lines
        if s.startswith("ppo_check ")
    )
    if len(blocks) != 20 or any(
        a["after"]["end_ns"] > b["before"]["begin_ns"] for a, b in pairwise(blocks)
    ):
        raise ValueError("expected ten sequential pairs")
    g, e = ([b for b in blocks if b["graph"] == mode] for mode in (True, False))
    trajectory = {
        **{
            key: check["shape"][key]
            for key in ("network", "inputs", "width", "actions", "batch", "rows")
        },
        "start": "ge" if check["graph_first"] else "eg",
        "weights": len(check["graph"]),
        "max_weight_diff": difference(check["graph"], check["eager"]),
        "max_loss_diff": difference(
            (f["loss"] for b in g for f in b["fits"]),
            (f["loss"] for b in e for f in b["fits"]),
        ),
        "record_ms": check["record_ns"] / 1e6,
        "graph_total_ms": (
            check["record_ns"] + sum(f["ns"] for b in g for f in b["fits"])
        )
        / 1e6,
        "eager_total_ms": sum(f["ns"] for b in e for f in b["fits"]) / 1e6,
    }
    for i in range(10):
        a, b = blocks[2 * i : 2 * i + 2]
        first = check["graph_first"] == (i % 2 == 0)
        if a["graph"] != first or b["graph"] == first:
            raise ValueError("unexpected order")
        row = {**trajectory, "pair": i, "first": "graph" if first else "eager"}
        for block in (a, b):
            if block["pair"] != i or block["warm"] != (i < 2):
                raise ValueError("unexpected block index or warmup")
            prefix = "graph_" if block["graph"] else "eager_"
            stats = metrics(block, check["shape"]["rows"], readings)
            row.update({prefix + k: v for k, v in stats.items()})
        x, y = row["graph_sm_mhz"], row["eager_sm_mhz"]
        row["clock_spread"] = abs(x - y) / max(x, y) if x and y else None
        if i >= 2:
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clocks", type=Path, help="timestamp,temperature.gpu,clocks.sm,memory.used"
    )
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    readings = clocks(args.clocks)
    data = [
        {"run": i, **row}
        for i, path in enumerate(args.logs, 1)
        for row in pairs(path, readings)
    ]
    writer = csv.DictWriter(sys.stdout, list(data[0]), lineterminator="\n")
    writer.writeheader()
    for row in data:
        writer.writerow(
            {k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()}
        )


if __name__ == "__main__":
    main()
