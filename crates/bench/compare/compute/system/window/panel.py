"""Validate each trial, derive the static choices, and bind all panel attempts."""

import hashlib
import json
import lzma
import math
import re
from statistics import median

from model import ARMS, CASES, CONTROLS, SIZES, SPANS, dimensions, require, sample

ARCHES = ("aarch64", "x86_64")
PANELS = {"develop": (0, 8), "validation": (8, 16), "a": (16, 56), "b": (56, 96)}
WARMUP = 3297451
BOUNDARIES = ("packed", "ready", "trained", "exported", "elapsed")
RESULTS = ("replay", "losses", "state", "greedy", "greedy_target")
FLAGS = [
    "--release",
    "--offline",
    "--locked",
    "--features",
    "cpu-fast,mlp-plan",
    "--lib",
    "--no-run",
    "--message-format=json",
    "--target",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encoded(item):
    return (json.dumps(item, sort_keys=True, allow_nan=False) + "\n").encode()


def fields(d, keys):
    require(
        isinstance(d, dict) and set(d) == set(keys.split()), "missing or extra fields"
    )


def positive(x):
    return type(x) is int and x > 0


def sha(x):
    require(type(x) is str and re.fullmatch(r"[a-f0-9]{64}", x), "invalid digest")


def seeds(path, expected):
    require(digest(path) == expected, "seed commitment")
    data = path.read_bytes()
    values = list(map(int, data.splitlines()))
    require(
        len(values) == len(set(values)) == 96
        and all(10**7 <= v < 10**9 for v in values)
        and data == "".join(f"{v}\n" for v in values).encode(),
        "invalid seeds",
    )
    return values


def check_metadata(host, build):
    fields(host, "arch affinity cpu bits governor threads clock_ns python libc")
    fields(
        build,
        "arch binary cargo cargo_config collector compiler_overrides compiler_trace "
        "cross flags home_paths_removed incremental model opt_level profile runner rustc "
        "sampler seeds source study validator zig",
    )
    arch = host["arch"]
    cpu = (
        r"implementer 0x[a-f0-9]+ part 0x[a-f0-9]+"
        if arch == "aarch64"
        else r"[A-Za-z0-9 +().,_-]{2,128}"
    )
    require(
        arch == build["arch"]
        and arch in ARCHES
        and positive(host["threads"])
        and host["threads"] == 1
        and host["bits"] == 64
        and len(host["affinity"]) == 1
        and type(host["affinity"][0]) is int
        and host["affinity"][0] >= 0
        and re.fullmatch(r"glibc [0-9]+\.[0-9]+", host["libc"])
        and positive(host["clock_ns"])
        and re.fullmatch(cpu, host["cpu"])
        and re.fullmatch(r"[a-z0-9_-]+", host["governor"])
        and re.fullmatch(r"3\.1[1-5]\.\d+", host["python"]),
        "invalid timing host",
    )
    for k in (
        "binary",
        "compiler_trace",
        "collector",
        "runner",
        "sampler",
        "seeds",
        "source",
        "study",
        "validator",
        "model",
    ):
        sha(build[k])
    target = arch + "-unknown-linux-gnu" + (".2.31" if arch == "x86_64" else "")
    require(
        build["opt_level"] == 3
        and build["profile"] == "release"
        and build["flags"] == [*FLAGS, target]
        and build["home_paths_removed"] is True
        and build["incremental"] is False
        and build["compiler_overrides"] is False
        and build["cargo_config"] == "empty"
        and all(
            re.fullmatch(r"[A-Za-z0-9 ()+._-]+", build[k])
            for k in ("rustc", "cargo", "cross", "zig")
        ),
        "invalid build description",
    )


def check_load(row, host, governors=()):
    fields(row, "load pressure_10s")
    pressure = row["pressure_10s"]
    load = row["load"]
    require(
        len(load) == 3
        and all(type(x) in (int, float) and 0 <= x < math.inf for x in load)
        and (
            pressure is None or type(pressure) in (int, float) and 0 <= pressure <= 100
        )
        and all(re.fullmatch(r"[a-z0-9_-]+", g) for g in governors),
        "invalid CPU observation",
    )
    ok = (
        load[0] <= 1.75
        and pressure is not None
        and pressure <= 10
        and all(g == host["governor"] for g in governors)
    )
    require(ok or host["arch"] == "x86_64", "CPU load, pressure, or governor")
    return ok


def order(names, shift):
    slots = (0, 1, 9, 2, 8, 3, 7, 4, 6, 5) if len(names) == 10 else (0, 1, 3, 2)
    return [names[(i + shift) % len(names)] for i in slots]


def check_fit(t, expected):
    fields(t, "arm elapsed exported packed ready trained work")
    times = [t[k] for k in BOUNDARIES]
    require(all(positive(x) for x in times) and times == sorted(times), "clock order")
    work = dict(t["work"])
    blocks = work.pop("blocks_ns")
    probe, setup, restore = (
        work.pop(k) for k in ("probe_ns", "lookup_ns", "restore_ns")
    )
    require(
        len(blocks) == 12
        and all(positive(x) for x in blocks)
        and all(type(x) is int and x >= 0 for x in (probe, setup, restore))
        and probe + setup + restore <= sum(blocks) <= t["trained"] - t["ready"]
        and (probe > 0 or not expected["checks"])
        and (setup > 0 or not expected["lookups"])
        and (restore > 0) == (t["arm"] == "resume"),
        "block clocks",
    )
    require(encoded(work) == encoded(expected), "projection work or decision changed")


def check_rows(rows, seed, number, spans):
    tasks = order(CASES, number) if spans else ["mix"]
    require(len(rows) == len(tasks), "incomplete trial")
    stamp = rows[0]["process"]
    fields(stamp, "pid warmup generation tick_ns median_tick_ns")
    require(
        all(positive(x) for x in stamp.values())
        and stamp["warmup"] == WARMUP
        and stamp["tick_ns"] <= stamp["median_tick_ns"],
        "warmup or clock",
    )
    for row, task in zip(rows, tasks, strict=True):
        fields(
            row,
            "process seed trial workload common replay check timings state losses greedy greedy_target",
        )
        require(
            type(row["seed"]) is type(row["trial"]) is int
            and (row["seed"], row["trial"], row["workload"]) == (seed, number, task)
            and encoded(row["process"]) == encoded(stamp)
            and positive(row["common"])
            and positive(row["check"]),
            "workload identity",
        )
        for key in RESULTS[:3]:
            sha(row[key])
        for key in RESULTS[3:]:
            actions = row[key]
            require(
                len(actions) == 13
                and all(
                    type(a) is int and 0 <= a < min(5, 13 - s)
                    for s, a in enumerate(actions)
                ),
                "illegal greedy choice",
            )
        checksum, ledger = sample(seed, task, tuple(spans or []))
        require(row["replay"] == checksum, "packed inventory replay")
        arms = (
            order(ARMS, CASES.index(task) + number % 4 + number // 4) + ["resume"]
            if spans
            else order(CONTROLS, number)
        )
        require([t["arm"] for t in row["timings"]] == arms, "arm order")
        for t in row["timings"]:
            check_fit(t, ledger[t["arm"]])
    return stamp["pid"]


def check_panel(header, rows, values, spans):
    fields(
        header, "panel host build previous selection elapsed_ns launches before after"
    )
    host = header["host"]
    check_metadata(host, header["build"])
    each = 4 if spans else 1
    require(
        len(rows) == each * len(values)
        and len(header["launches"]) == len(values)
        and positive(header["elapsed_ns"]),
        "incomplete panel",
    )
    quiet = check_load(header["before"], host)
    quiet &= check_load(header["after"], host)
    total = 0
    processes = set()
    previous_end = 0
    for number, (launch, seed) in enumerate(
        zip(header["launches"], values, strict=True)
    ):
        fields(launch, "pid start_ns elapsed_ns before after governors")
        governors = launch["governors"]
        require(type(governors) is list and len(governors) == 2, "governor count")
        quiet &= check_load(launch["before"], host, governors)
        quiet &= check_load(launch["after"], host, governors)
        part = rows[each * number : each * (number + 1)]
        pid = check_rows(part, seed, number, spans)
        measured = part[0]["process"]["generation"] + sum(
            r["check"] + r["common"] + sum(t["elapsed"] for t in r["timings"])
            for r in part
        )
        require(
            positive(launch["pid"])
            and launch["pid"] == pid
            and positive(launch["start_ns"])
            and launch["start_ns"] >= previous_end
            and positive(launch["elapsed_ns"])
            and measured < launch["elapsed_ns"],
            "process or timing",
        )
        processes.add((pid, launch["start_ns"]))
        previous_end = launch["start_ns"] + launch["elapsed_ns"]
        total += launch["elapsed_ns"]
    wall = previous_end - header["launches"][0]["start_ns"]
    require(total <= wall <= header["elapsed_ns"], "panel clock")
    return processes, quiet


def scores(rows, n):
    values = {a: [] for a in CONTROLS}
    for row in rows:
        sizes = dimensions(row["seed"], "mix")
        for t in row["timings"]:
            vals = zip(sizes, t["work"]["blocks_ns"], strict=True)
            values[t["arm"]].append(sum(ns for size, ns in vals if size == n))
    return {a: median(v) for a, v in values.items()}


def choose(panels):
    spans = []
    for n in SIZES:
        dev = scores(panels["develop"], n)
        valid = scores(panels["validation"], n)
        best = sorted(CONTROLS, key=dev.get)[:2]
        chosen = min(best, key=lambda a: (valid[a], CONTROLS.index(a)))
        spans.append(SPANS[CONTROLS.index(chosen)])
    return spans


def attempt(key, host, build, previous, spans):
    return {
        "panel": key,
        "host": host,
        "build": build,
        "previous": previous,
        "selection": spans,
    }


def names(arch, phases):
    files = {
        f"{arch}-{k}.{ext}" for k in phases for ext in ("jsonl.xz", "attempt.json")
    }
    if "validation" in phases:
        files.add(f"{arch}-selection.json")
    return files


def read(folder, phases, host, build, values):
    """Replay all earlier panels before accepting the next link."""
    require(tuple(phases) == tuple(PANELS)[: len(phases)], "panel order")
    headers, panels = {}, {}
    previous = spans = None
    quiet = True
    used = set()
    arch = host["arch"]
    for key in phases:
        path = folder / f"{arch}-{key}.jsonl.xz"
        with lzma.open(path) as src:
            header = json.loads(src.readline())
            rows = [json.loads(line) for line in src]
        registered = attempt(key, host, build, previous, spans)
        require(
            (folder / f"{arch}-{key}.attempt.json").read_bytes() == encoded(registered)
            and encoded({k: header[k] for k in registered}) == encoded(registered),
            "attempt chain",
        )
        lo, hi = PANELS[key]
        processes, clean = check_panel(header, rows, values[lo:hi], spans)
        require(used.isdisjoint(processes), "repeated process")
        used.update(processes)
        quiet &= clean
        headers[key] = header
        panels[key] = rows
        previous = digest(path)
        if key == "validation":
            spans = choose(panels)
            require(
                (folder / f"{arch}-selection.json").read_bytes() == encoded(spans),
                "static selection",
            )
    return headers, panels, used, previous, spans, quiet
