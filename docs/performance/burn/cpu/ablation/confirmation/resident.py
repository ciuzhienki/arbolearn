"""Identify shared CPU speed changes without rebuilding q_control.

Start two workers of one build and keep one idle while timing the other.
Both workers and a scalar Python reference run serially on the same CPU.
"""

import argparse
import csv
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter_ns, thread_time_ns

sys.path.insert(0, str(Path.cwd() / "bench/compare/training"))
import control_config as cfg


def scalar():
    n = 200_000
    start = perf_counter_ns()
    cpu = thread_time_ns()
    value = sum(range(n))
    measured = thread_time_ns() - cpu
    wall = perf_counter_ns() - start
    if value != n * (n - 1) // 2:
        raise ValueError("wrong integer sum")
    return measured, wall


def invoke(w, op, count, expected):
    result = cfg.call(w, {op: count})
    ns = result.pop("times_ns")
    if len(ns) != count or not all(type(v) is int and v > 0 for v in ns):
        raise ValueError("invalid raw timing")
    if expected.setdefault(op, result) != result:
        raise ValueError("worker output changed")
    return ns


def sample(w, expected, slot, turn, position, start):
    at = perf_counter_ns() - start
    left, wall_left = scalar()
    before = cfg.scheduling(w)
    train = invoke(w, "train", 5, expected)
    infer = invoke(w, "infer", 1001, expected)
    threads = cfg.time_by_thread(before, cfg.scheduling(w))
    right, wall_right = scalar()
    cpu = sum(v["cpu_ms"] for v in threads)
    wait = sum(v["runnable_ms"] for v in threads)
    return {
        "ns": at,
        "turn": turn,
        "slot": slot,
        "position": position,
        "train_ns": median(train),
        "infer_ns": median(infer),
        "cpu_ms": cpu,
        "runnable_ms": wait,
        "scalar_before_ns": left,
        "scalar_after_ns": right,
        "scalar_before_wall_ns": wall_left,
        "scalar_after_wall_ns": wall_right,
        "raw_train": " ".join(map(str, train)),
    }


def capture(args):
    meta = cfg.configure(args, cuda=False)
    settings = cfg.settings(args, args.task, "double", 41)
    seen = {}
    with ExitStack() as stack:
        workers = []
        identity = None
        for _ in range(2):
            w = stack.enter_context(
                cfg.process(
                    [str(args.program), json.dumps(settings, sort_keys=True), "--serve"]
                )
            )
            h = cfg.require_host_result(cfg.read(w))
            cfg.check_build(h, "cpu", True)
            if h["model_transfer"] or not h["build"]["cpu_fast"]:
                raise ValueError("need resident cpu-fast")
            record = cfg.replay_metadata(h, settings) | {"build": h["build"]}
            if workers and record != identity:
                raise ValueError("different replay")
            identity = record
            invoke(w, "train", 15, seen)
            invoke(w, "infer", 1501, seen)
            workers.append(w)
        scalar()
        start = perf_counter_ns()
        rows = []
        turn = 0
        while not turn or perf_counter_ns() - start < args.seconds * 1e9:
            for pos in (0, 1):
                slot = pos ^ (turn % 2)
                rows.append(sample(workers[slot], seen, slot, turn, pos, start))
            turn += 1
        duration = perf_counter_ns() - start
        if cfg.call(workers[0], "verify") != cfg.call(workers[1], "verify"):
            raise ValueError("final weights differ")
    cfg.check_programs(meta, args)
    return meta | identity | {"elapsed_ns": duration, "turns": turn}, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("program", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--task", choices=("lake", "cliff", "inventory"), default="inventory"
    )
    p.add_argument("--seconds", type=int, default=85)
    p.set_defaults(
        workers=1,
        jax=False,
        engine="burn",
        boundary="fit",
        inference="resident",
        batch=63,
        hidden=95,
        steps=35,
        sync=8,
    )
    args = p.parse_args()
    args.program = args.program.resolve(strict=True)
    if args.seconds < 1 or args.seconds > 240:
        p.error("duration out of range")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        p.error("use a fresh file")
    meta, rows = capture(args)
    with args.output.open("x") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with args.output.with_suffix(".json").open("x") as f:
        print(json.dumps(meta, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
