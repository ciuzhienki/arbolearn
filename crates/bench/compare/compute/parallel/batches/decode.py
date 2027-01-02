"""Validate one complete service transcript without a CUDA dependency."""

import math
import re
from statistics import median

import panels as p
from panels import require

SETUP = (
    "model",
    "rows",
    "normalize",
    "pack",
    "alloc",
    "upload",
    "input",
    "output",
    "roots",
    "launches",
)
CLOCK = (
    "i",
    "service",
    "solve",
    "collect",
    "download",
    "check",
    "copy",
    "compare",
    "reset",
    "issued",
)
GROUPS = ("best", "mode", "optimal")
FIELDS = ("all_states", "changed_roots", "ties", "losses", "sum", "worst")


def integer(s):
    require(s.isascii() and s.isdigit() and len(s) <= 20, "bad unsigned integer")
    n = int(s)
    require(n < (1 << 64) and str(n) == s, "integer overflow or noncanonical value")
    return n


def number(s):
    v = float(s)
    require(math.isfinite(v), "nonfinite quantity")
    return v


def timings(job, take):
    setup = dict(zip(SETUP, map(integer, take("setup", 10)), strict=True))
    gpu = job.method in p.GPU
    if job.method in p.DIRECT:
        require(setup["rows"] == setup["normalize"] == 0, "direct setup")
    else:
        require(setup["rows"] and setup["normalize"], "missing graph setup")
    if gpu:
        require(setup["pack"] and setup["upload"], "missing upload")
    else:
        require(
            all(
                setup[k] == 0
                for k in ("pack", "upload", "input", "output", "roots", "launches")
            ),
            "unexpected device setup",
        )
    calls = []
    for i in range(10):
        row = dict(zip(CLOCK, map(integer, take("call", 10)), strict=True))
        elapsed = row["solve"] + row["collect"] + row["download"]
        require(
            row["i"] == i and 0 < row["solve"] <= elapsed <= row["service"],
            "invalid call",
        )
        require((row["download"] > 0) == gpu, "missing download")
        if i in (0, 9):
            require(row["copy"] > 0, "missing full copy")
        else:
            require(row["copy"] == row["compare"] == 0, "extra full copy")
        require((row["reset"] > 0) == (i > 0), "invalidation missing")
        require(row["issued"] == setup["launches"], "launch count")
        calls.append(row)
    return setup, calls


def shape(job, setup, take):
    *fields, pattern = take("shape", 6)
    s, a, e, actions, branches = map(integer, fields)
    layers = [tuple(map(integer, item.split(","))) for item in pattern.split("/")]
    require(all(len(x) == 2 and x[0] > 0 for x in layers), "invalid layer encoding")
    require(
        sum(x for x, _ in layers) == s and sum(y for _, y in layers) == a, "graph shape"
    )
    require(layers[-1] == (1, 0) and a <= e <= 2 * a, "terminal and outcome count")
    require(job.n + job.h <= s <= job.n + 64 * (job.h - 1) + 1, "state count")
    require(job.n * job.w <= a <= job.n * job.w + 352 * (job.h - 1), "action count")
    if job.variant == "split":
        require(job.h + 1 <= len(layers) <= 4 * job.h + 1, "split depth")
        step = (job.n + 3) // 4
        prefix = [
            (min(step, job.n - i), job.w * min(step, job.n - i))
            for i in range(0, job.n, step)
        ]
    else:
        require(len(layers) == job.h + 1, "horizon")
        prefix = [(job.n, job.n * job.w)]
    require(layers[: len(prefix)] == prefix, "root geometry")
    require(
        all(n <= 64 and 2 * n <= k <= 9 * n for n, k in layers[len(prefix) : -1]),
        "inventory menu",
    )
    count = len(job.roles)
    if job.method == "points":
        spare = actions - (a - job.n * job.w)
        limit = 4 if job.h == 1 else 32
        require(
            2 * job.n <= spare <= limit * job.n
            and actions <= branches <= 2 * actions
            and branches < e,
            "breakpoint count",
        )
    else:
        require((actions, branches) == (count * a, count * e), "work count")
    if job.method in p.GPU:
        b = 4 if job.method.endswith("32") else 8
        dims = p.arrays(s, a, e, job.n, b, count)
        require(
            dims == (setup["input"], setup["output"], setup["roots"]), "buffer sizes"
        )
        require(sum(dims) <= 2 * p.GIB, "device reservation")
        passes = count if job.method.startswith("sep") else 1
        require(setup["launches"] == 1 + passes * len(layers), "launches")
    return {
        "states": s,
        "slots": a,
        "outcomes": e,
        "actions": actions,
        "branches": branches,
        "layers": pattern,
    }


def statistics(job, role, states, take):
    name, *data = take("stat", 22)
    require(name == role, "missing or reordered rule")
    row = dict(
        zip(
            ("value_error", "policy_error", "mass_error"),
            map(number, data[:3]),
            strict=True,
        )
    )
    approx = job.method.endswith("32")
    require(all(v >= 0 for v in row.values()), "negative error")
    require(row["mass_error"] <= (2e-5 if approx else 2e-12), "normalization")
    if not approx:
        limit = 0 if role == "max" else 2e-12
        require(max(row["value_error"], row["policy_error"]) <= limit, "accuracy")
    for i, group in enumerate(GROUPS):
        lo = 3 + 6 * i
        all_changes, changed, ties, lost = map(integer, data[lo : lo + 4])
        total, worst = map(number, data[lo + 4 : lo + 6])
        require(
            ties + lost == changed <= job.n and changed <= all_changes < states,
            "readout counts",
        )
        if not approx and role != "max":
            if group == "best":
                require(worst <= 4e-12 * 4, "root score gap")
            if group == "mode":
                require(worst <= 4e-12, "root probability gap")
        if group == "optimal":
            require(all_changes == ties + lost, "optimal comparison")
        if role == "max" and not approx:
            require(all_changes == 0, "binary64 max mismatch")
        require(
            0 <= worst <= total <= lost * worst * (1 + 1e-10) + 1e-13
            and (lost > 0) == (worst > 0),
            "loss aggregate",
        )
        for k, x in zip(
            FIELDS, (all_changes, changed, ties, lost, total, worst), strict=True
        ):
            row[f"{group}_{k}"] = x
        row[f"{group}_mean"] = total / job.n
    del row["optimal_all_states"]
    return row


def expected_files(job, work):
    s, a, e = (work[k] for k in ("states", "slots", "outcomes"))
    levels = len(work["layers"].split("/"))
    files = {"input.bin": 32 + 8 * (levels + 1) + 32 * s + 16 * a + 32 * e}
    for role in job.roles:
        files[f"{role}.root"] = 16 * job.n
        if job.method in p.DIRECT:
            files["direct.full"] = 16 * (s - 1)
        else:
            files[f"{role}.full"] = 24 * s + 16 * a
    return files


def check_files(job, work, files):
    expected = expected_files(job, work)
    require(set(files) == set(expected), "missing output array")
    for name, n in expected.items():
        info = files[name]
        require(
            set(info) == {"size", "sha256", "hash_ns"} and info["size"] == n,
            "unexpected array size",
        )
        require(re.fullmatch("[0-9a-f]{64}", info["sha256"]), "invalid digest")
        require(
            type(info["hash_ns"]) is int and 0 < info["hash_ns"] < 120 * 10**9,
            "hash clock",
        )


def parse(job, text):
    require(text.isascii() and text.endswith("\n"), "partial transcript")
    lines = iter(text.splitlines())
    pending = next(lines, None)

    def take(tag, count):
        nonlocal pending
        require(pending is not None, "short transcript")
        name, *fields = pending.split("\t")
        require(name == tag and len(fields) == count, f"expected {tag}")
        pending = next(lines, None)
        return fields

    setup, calls = timings(job, take)
    write = list(map(integer, take("write", 3)))
    work = shape(job, setup, take)
    stats = {}
    samples = []
    for role in job.roles:
        direct = job.method in p.DIRECT
        if not direct:
            stats[role] = statistics(job, role, work["states"], take)
        ids = []
        gaps = []
        while pending and pending.startswith(f"sample\t{role}\t"):
            _, root, value, *data = take("sample", 10)
            i = integer(root)
            ids.append(i)
            slots = list(map(integer, data[:4]))
            scores = list(map(number, data[4:]))
            require(
                i < job.n and max(slots) < job.w and min(scores) >= 0, "sample range"
            )
            require(abs(number(value)) <= 4, "expected value range")
            if direct:
                require(len(set(slots)) == 1 and not any(scores), "direct sample")
            else:
                require(
                    all(
                        x <= stats[role][f"{k}_worst"]
                        for k, x in zip(GROUPS, scores, strict=True)
                    ),
                    "sample loss",
                )
            gaps.append(scores)
            samples.append([role, i, number(value), *slots, *scores])
        k = min(8, job.n)
        require(
            ids[:k] == list(range(k)) and ids == sorted(set(ids)) and len(ids) <= k + 3,
            "sample coverage",
        )
        if not direct:
            for j, group in enumerate(GROUPS):
                require(
                    max(row[j] for row in gaps) == stats[role][f"{group}_worst"],
                    "worst case missing",
                )
    audit = integer(take("audit", 1)[0])
    require(pending is None and audit >= sum(write), "audit clock or extra output")
    timing = {
        "reset_ns": sum(c["reset"] for c in calls),
        "all_services_ns": sum(c["service"] for c in calls),
        "setup_ns": sum(setup[k] for k in SETUP[:6]),
        "cold_ns": calls[0]["service"],
        "warm_ns": calls[1]["service"] + calls[2]["service"],
        **{
            f"{k}_ns": median(c[k] for c in calls[3:])
            for k in ("service", "solve", "collect", "download")
        },
        "copies_ns": calls[0]["copy"] + calls[-1]["copy"],
        "checks_ns": sum(c["check"] + c["compare"] for c in calls),
        "audit_ns": audit,
        "writes_ns": sum(write),
    }
    return {
        "setup": setup,
        "work": work,
        "timing": timing,
        "stats": stats,
        "samples": samples,
    }
