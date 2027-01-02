"""Measure the eight Rust readers on a single core and verify saved clocks."""

import gzip
import json
import math
import os
import platform
import subprocess
from hashlib import sha256
from statistics import fmean, median

from native import METHODS, estimates
from payoff import check, replay

PASSES = 16


def input_lines(menus, key):
    check(len(menus) == 48, "need the 16 game calibration batch")
    return [line for root in menus for line, *_ in replay(root, key, 128)]


def measure(exe, menus, key, path):
    core = sorted(os.sched_getaffinity(0))
    check(len(core) == 1, "pin to one CPU first")
    lines = input_lines(menus, key)
    data = "\n".join(lines).encode()
    result = {
        "machine": platform.machine(),
        "affinity": core,
        "nice": os.nice(0),
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "reader": sha256(exe.read_bytes()).hexdigest(),
        "inputs": sha256(data).hexdigest(),
    }
    for name, arg in (("passes", str(PASSES)), ("latency", "latency")):
        proc = subprocess.check_output([exe, arg], input=data)
        result[name] = proc.decode().splitlines()
    with gzip.open(path, "xt", encoding="ascii") as out:
        json.dump(result, out, allow_nan=False)


def summarize(meta, count, sums):
    check(len(meta["affinity"]) == 1, "affinity")
    check(meta["machine"] and meta["compiler"] and len(meta["reader"]) == 64, "host")
    n = len(METHODS)
    passes = meta["passes"]
    check(len(passes) == PASSES * n, "pass count")
    ns = {m: [] for m in METHODS}
    for index, line in enumerate(passes):
        r, j, name, elapsed, value = line.split()
        k, step = divmod(index, n)
        position = step if k % 2 == 0 else n - 1 - step
        expected = METHODS[(k // 2 + position) % n]
        check((int(r), int(j), name) == (k, step, expected), "pass order")
        check(int(elapsed) > 0 and abs(float(value) - sums[name]) < 1e-8, "pass result")
        ns[name].append(int(elapsed) / count)
    lat = {m: [] for m in METHODS}
    check(len(meta["latency"]) == count, "latency count")
    for line in meta["latency"]:
        for name, x in zip(METHODS, json.loads(line), strict=True):
            check(type(x) is int and x > 0, "latency")
            lat[name].append(x)
    result = []
    for name in METHODS:
        data = sorted(lat[name])
        row = {
            "method": name,
            "packets": count,
            "passes": PASSES,
            "mean_low_ns": min(ns[name]),
            "mean_median_ns": median(ns[name]),
            "mean_high_ns": max(ns[name]),
        }
        for q in (50, 95, 99, 100):
            row[f"p{q}_ns"] = data[math.ceil(q * count / 100) - 1]
        result.append(row)
    return result


def review(exe, menus, key, path):
    with gzip.open(path, "rt", encoding="ascii") as stream:
        meta = json.load(stream)
    lines = input_lines(menus, key)
    check(sha256("\n".join(lines).encode()).hexdigest() == meta["inputs"], "inputs")
    check(len(lines) == 6144, "clock packets")
    rows = list(estimates(exe, lines))
    check(len(rows) == len(lines), "score count")
    sums = {m: fmean(row[m] for row in rows) * len(rows) for m in METHODS}
    return summarize(meta, len(lines), sums)
