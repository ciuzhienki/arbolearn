"""Observe whole-device residency in separate, untimed continuation runs."""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live" / "layouts"))
import run

RUST = ("alias", "published", "jax4")
PANELS = {
    "pair": ("lake", RUST),
    "cliff": ("cliff", RUST),
    "joint": ("lake", ("jax4", "vjp", "naive")),
}
INTERVAL = 0.010


def read_bytes(sample):
    used = sample()
    if type(used) is not int or used < 0:
        raise RuntimeError("unavailable device counter")
    return used


def measure(sample, invoke):
    """Sample before creation, throughout the child, and after wait4."""
    base = peak = read_bytes(sample)
    gap = count = 0
    previous = time.monotonic_ns()
    with ThreadPoolExecutor(max_workers=1) as pool:
        child = pool.submit(invoke)
        while not child.done():
            used = read_bytes(sample)
            now = time.monotonic_ns()
            gap = max(gap, now - previous)
            previous = now
            peak = max(used, peak)
            count += 1
            time.sleep(INTERVAL)
        child.result()
    gap = max(gap, time.monotonic_ns() - previous)
    if peak == base:
        raise RuntimeError("no device usage observed")
    return {
        "before": base,
        "high": peak,
        "after": read_bytes(sample),
        "samples": count,
        "max_gap_ns": gap,
    }


def plan():
    for panel, (task, arms) in PANELS.items():
        for i, row in enumerate(run.orders(arms, 1, known=run.RUNNERS), 1):
            for arm in row:
                yield panel, task, i, arm


def collect(out, anchors, binaries, workers, sample):
    for panel in PANELS:
        (out / panel).mkdir()
    with (out / "samples.jsonl").open("x") as sink:
        for panel, task, i, arm in plan():
            folder = out / panel
            anchor = (anchors / f"alias-{task}.json").resolve(strict=True)
            stats = measure(
                sample,
                partial(run.run, folder, task, anchor, binaries, (arm,), i, workers),
            )
            meta = json.loads((folder / "orders.jsonl").read_text().splitlines()[-1])
            if meta["name"] != f"{i:02}-{arm}":
                raise ValueError("unexpected worker")
            record = dict(panel=panel, arm=arm, index=i, ok=meta["ok"], **stats)
            print(json.dumps(record, separators=(",", ":")), file=sink, flush=True)


def summarize(source):
    rows = [json.loads(row) for row in source]
    actual = [(r["panel"], r["index"], r["arm"]) for r in rows]
    if actual != [(p, i, arm) for p, _, i, arm in plan()]:
        raise ValueError("wrong or incomplete sampling order")
    groups = {}
    for row in rows:
        if (
            any(
                type(row[k]) is not int or row[k] < 0
                for k in ("before", "after", "high", "samples", "max_gap_ns")
            )
            or type(row["ok"]) is not bool
            or row["high"] <= row["before"]
            or not row["samples"]
            or not row["max_gap_ns"]
        ):
            raise ValueError("invalid observation")
        groups.setdefault(f"{row['panel']}/{row['arm']}", []).append(row)
    result = {}
    for key, runs in groups.items():
        deltas = [(r["high"] - r["before"]) / 2**20 for r in runs]
        outside = [r[k] / 2**20 for r in runs for k in ("before", "after")]
        result[key] = {
            "n": len(runs),
            "failed": [r["index"] for r in runs if not r["ok"]],
            "sampled_change_mib": [min(deltas), median(deltas), max(deltas)],
            "idle_mib": [min(outside), max(outside)],
            "samples": sum(r["samples"] for r in runs),
            "max_gap_ms": max(r["max_gap_ns"] for r in runs) / 1e6,
        }
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    take = commands.add_parser("sample")
    for name in ("out", "anchors", "binaries", "workers"):
        take.add_argument(name, type=Path)
    commands.add_parser("summary").add_argument("file", type=Path)
    args = cli.parse_args()
    if args.command == "sample":
        # Accept either a flat worker bundle or the source tree.
        if not (HERE / "_isolated.py").exists():
            sys.path.insert(0, str(HERE.parents[5] / "crates/device/bench"))
        from _isolated import device_bytes

        with device_bytes(True) as sample:
            if sample is None:
                cli.error("requires a single visible NVML device")
            args.out.mkdir()
            collect(args.out, args.anchors, args.binaries, args.workers, sample)
        path = args.out / "samples.jsonl"
    else:
        path = args.file
    with path.open() as source:
        print(json.dumps(summarize(source), indent=2))


if __name__ == "__main__":
    main()
