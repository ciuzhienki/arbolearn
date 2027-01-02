"""Check commitments, paired process records, and the fixed policy selection."""

import hashlib
import json
import lzma
import math
import re
from statistics import median

from model import ARMS, CASES, CONTROLS, require, sample

PANELS = {"develop": (0, 6), "validation": (6, 12), "a": (12, 48), "b": (48, 84)}
WARMUP = 3_271_641
BOUNDARIES = ("packed", "ready", "trained", "exported", "elapsed")
RESULTS = ("losses", "state", "greedy", "greedy_target")
BUILD_FLAGS = [
    "--release",
    "--offline",
    "--locked",
    "--features",
    "cpu-fast,mlp-plan",
    "--lib",
    "--no-run",
    "--message-format=json",
    "--target",
    "aarch64-unknown-linux-gnu",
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
    require(type(x) is str and re.fullmatch("[a-f0-9]{64}", x), "digest")


def seeds(path, expected):
    require(digest(path) == expected, "seed commitment")
    values = list(map(int, path.read_bytes().splitlines()))
    require(
        len(values) == len(set(values)) == 84
        and all(10**7 <= x < 10**9 for x in values)
        and path.read_bytes() == "".join(f"{s}\n" for s in values).encode(),
        "invalid seeds",
    )
    return values


def check_metadata(host, build):
    fields(host, "arch affinity cpu bits governor threads clock_ns python")
    fields(
        build,
        "arch binary cargo cargo_config collector compiler_overrides compiler_trace "
        "cross flags home_paths_removed incremental model opt_level profile runner rustc "
        "sampler seeds source study validator zig",
    )
    require(
        host["arch"] == build["arch"] == "aarch64"
        and host["threads"] == 1
        and host["bits"] == 64
        and len(host["affinity"]) == 1
        and type(host["affinity"][0]) is int
        and host["affinity"][0] >= 0
        and positive(host["clock_ns"])
        and re.fullmatch(r"implementer 0x[a-f0-9]+ part 0x[a-f0-9]+", host["cpu"])
        and re.fullmatch(r"[a-z0-9_-]+", host["governor"])
        and re.fullmatch(r"3\.1[1-5]\.\d+", host["python"]),
        "invalid timing environment",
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
    require(
        build["opt_level"] == 3
        and build["flags"] == BUILD_FLAGS
        and build["profile"] == "release"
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


def check_load(item):
    fields(item, "load pressure_10s")
    load = item["load"]
    pressure = item["pressure_10s"]
    require(
        len(load) == 3
        and all(type(x) in (float, int) and 0 <= x < math.inf for x in load)
        and load[0] <= 1.75
        and type(pressure) in (float, int)
        and 0 <= pressure <= 10,
        "CPU load or pressure",
    )


def order(items, shift):
    return [items[(i + shift) % 6] for i in (0, 1, 5, 2, 4, 3)]


def check_fit(timing, first, expected):
    fields(
        timing,
        "arm elapsed exported greedy greedy_target losses packed ready state trained work",
    )
    times = [timing[k] for k in BOUNDARIES]
    require(
        all(positive(t) for t in times) and times == sorted(times),
        "out-of-order timestamps",
    )
    w = dict(timing["work"])
    require(all(type(v) is int and v >= 0 for v in w.values()), "negative count")
    setup, restart = w.pop("lookup_ns"), w.pop("restore_ns")
    require(
        w == expected
        and setup + restart <= timing["trained"] - timing["ready"]
        and (restart > 0) == (timing["arm"] == "resume"),
        "projection counts or timing",
    )
    sha(timing["losses"])
    sha(timing["state"])
    for field in ("greedy", "greedy_target"):
        actions = timing[field]
        require(
            len(actions) == 11 and all(type(a) is int and 0 <= a < 4 for a in actions),
            "action range",
        )
    require(all(timing[k] == first[k] for k in RESULTS), "training mismatch")


def check_rows(rows, seed, warmup, number, blind):
    require(len(rows) == 6, "workload count")
    stamp = rows[0]["process"]
    fields(stamp, "pid warmup generation tick_ns median_tick_ns")
    require(
        all(positive(x) for x in stamp.values())
        and stamp["warmup"] == warmup
        and stamp["tick_ns"] <= stamp["median_tick_ns"],
        "warmup or clock",
    )
    expected = sample(seed)
    for row, task in zip(rows, order(CASES, number), strict=True):
        fields(row, "process seed trial workload common replay check timings")
        require(
            type(row["seed"]) is type(row["trial"]) is int
            and (row["process"], row["seed"], row["trial"], row["workload"])
            == (stamp, seed, number, task)
            and positive(row["common"])
            and positive(row["check"]),
            "workload identity",
        )
        identity, work = expected[task]
        require(identity == row["replay"], "packed replay checksum")
        shift = CASES.index(task) + number + (number // 6 if blind else 0)
        names = order(ARMS, shift) + ["resume"]
        times = row["timings"]
        require([t["arm"] for t in times] == names, "arm order")
        for t in times:
            check_fit(t, times[0], work[t["arm"]])
    return stamp["pid"]


def check_panel(header, rows, selected, warmup):
    fields(
        header, "panel host build previous selection elapsed_ns launches before after"
    )
    check_metadata(header["host"], header["build"])
    check_load(header["before"])
    check_load(header["after"])
    require(
        len(rows) == 6 * len(selected)
        and len(header["launches"]) == len(selected)
        and positive(header["elapsed_ns"]),
        "incomplete panel",
    )
    processes = set()
    total = 0
    for i, (launch, seed) in enumerate(zip(header["launches"], selected, strict=True)):
        fields(launch, "pid elapsed_ns before after governors")
        require(
            launch["governors"] == [header["host"]["governor"]] * 2, "governor changed"
        )
        check_load(launch["before"])
        check_load(launch["after"])
        block = rows[6 * i : 6 * i + 6]
        pid = check_rows(block, seed, warmup, i, header["panel"] in ("a", "b"))
        measured = block[0]["process"]["generation"] + sum(
            r["check"] + r["common"] + sum(t["elapsed"] for t in r["timings"])
            for r in block
        )
        require(
            pid == launch["pid"]
            and pid not in processes
            and positive(launch["elapsed_ns"])
            and measured < launch["elapsed_ns"],
            "process identity or clock",
        )
        processes.add(pid)
        total += launch["elapsed_ns"]
    require(total <= header["elapsed_ns"], "panel time")
    return processes


def choose(rows):
    def medians(task, phase):
        return {
            a: median(
                t["elapsed"]
                for r in rows[phase]
                if r["workload"] == task
                for t in r["timings"]
                if t["arm"] == a
            )
            for a in CONTROLS
        }

    chosen = {}
    for task in CASES:
        develop, valid = medians(task, "develop"), medians(task, "validation")
        top = sorted(CONTROLS, key=develop.get)[:2]
        chosen[task] = min(top, key=lambda a: (valid[a], CONTROLS.index(a)))
    return chosen


def attempt(key, host, build, previous, selection):
    return {
        "panel": key,
        "host": host,
        "build": build,
        "previous": previous,
        "selection": selection,
    }


def read(folder, phases, host, build, values):
    """Validate the exact history before starting a panel or reporting any result."""
    require(tuple(phases) == tuple(PANELS)[: len(phases)], "panel order")
    names = {f"{p}.{suffix}" for p in phases for suffix in ("jsonl.xz", "attempt.json")}
    if "validation" in phases:
        names.add("selection.json")
    files = {folder / name for name in names}
    require(
        folder.is_dir()
        and not folder.is_symlink()
        and set(folder.iterdir()) == files
        and all(p.is_file() and not p.is_symlink() for p in files),
        "missing or extra attempts",
    )
    headers = {}
    panels = {}
    used = set()
    previous = selection = None
    for phase in phases:
        path = folder / f"{phase}.jsonl.xz"
        with lzma.open(path) as f:
            header = json.loads(f.readline())
            rows = [json.loads(line) for line in f]
        registered = attempt(phase, host, build, previous, selection)
        require(
            (folder / f"{phase}.attempt.json").read_bytes() == encoded(registered)
            and all(header[k] == v for k, v in registered.items()),
            "attempt or chain changed",
        )
        lo, hi = PANELS[phase]
        processes = check_panel(header, rows, values[lo:hi], WARMUP)
        require(used.isdisjoint(processes), "duplicate process")
        used.update(processes)
        panels[phase] = rows
        headers[phase] = header
        previous = digest(path)
        if phase == "validation":
            selected = folder / "selection.json"
            require(
                selected.read_bytes() == encoded(choose(panels)),
                "fixed selection changed",
            )
            selection = digest(selected)
    return headers, panels, used, previous, selection
