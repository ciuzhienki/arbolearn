"""Separate the work of each deployable method from the shared collection harness."""

import gzip
from collections import Counter

from phase_data import (
    BLIND,
    BUDGETS,
    FIXED,
    PANELS,
    SLOTS,
    TASKS,
    TIMERS,
    TIMING,
    e,
    require,
)

MODEL = e.data.MODEL.size
SELECTORS = {
    "S": ("NR", "TA", "rank_v", "build_v"),
    "shift": ("NR", "TR", "rank_v", "build_v"),
    "early": ("NR", "TA", "rank_x", "build_x"),
    "matched": ("NR", "TA", "rank_sub", "build_sub"),
    "H": ("NR", "NR", "rank_v", "build_v"),
    "reuse": ("TA", "TA", "rank_both", "build_x"),
    "late": ("TA", "TA", "rank_late", "build_v"),
}


def times(folder, name):
    aggregates = {(task, t): Counter() for task in TASKS for t in BUDGETS}
    with gzip.open(folder / f"{name}.time.gz", "rb") as f:
        for task in TASKS:
            for _ in range(PANELS[name]):
                values = iter(e.records.numbers(f, TIMING))
                for t in BUDGETS:
                    row = {key: next(values) for key in TIMERS}
                    require(
                        row["train"] > 0 and row["extension"] > 0,
                        "missing training costs",
                    )
                    require(
                        (name in BLIND) == (row["TA_infer_uniform"] > 0),
                        "blind timing boundary",
                    )
                    aggregates[task, t].update(row)
        require(not f.read(1), "extra timing records")
    return aggregates


def methods():
    yield from SELECTORS
    yield "local"
    yield "quadratic"
    yield "tuned_NR"
    for rule in ("K", "U"):
        for grid in SLOTS:
            yield f"{rule}_{grid}"


def standalone(name, t, fixed, ns, batch_bytes):
    short = 3 * t // 4
    v = t - short
    neural = name not in ("local", "quadratic")
    selected = name in SELECTORS
    lookup = ranked = backups = reads = averages = saved = waiting = 0
    buffer = avg = probe = rank = plan = build = 0.0
    if selected:
        src, dst, selector, table = SELECTORS[name]
        continuation = src != dst
        steps = short if dst[0] == "N" else t
        ranked = {"early": short, "reuse": t}.get(name, v)
        draws = t
        averages = 14 if continuation else 7
        reads = 63
        avg = sum(ns[f"{src}_average_{a}"] for a in FIXED)
        if continuation:
            prefix = 5 if dst == "TR" else 6
            saved = prefix * MODEL
            reads += prefix * 7 + 9 - prefix
            avg += ns["avg_TR" if dst == "TR" else "avg_" + name]
        if name in ("S", "shift"):
            waiting = v * batch_bytes
            buffer = ns["buffer"]
        lookup = backups = 210
        probe = ns[src + "_probe"]
        build = ns[table]
        if name == "reuse":
            build += ns["build_v"] + ns["merge"]
        rank = ns[selector]
        inference = ns["infer_" + ("TR" if name == "shift" else name)]
    elif neural:
        group, dst = name.split("_")
        rule = FIXED[{"tuned": fixed[0], "K": fixed[-1], "U": 0}[group]]
        draws = steps = short if dst[0] == "N" else t
        reads, averages = 9, 1
        avg = ns[f"{dst}_average_{rule}"]
        inference = ns[f"{dst}_infer_{rule}"]
    else:
        draws = t
        steps = 0
        backups = 90
        ranked = t
        build = ns["build_x"] + ns["build_v"] + ns["merge"]
        plan = ns["plan"] + ns["regress"] * (name == "quadratic")
        inference = ns[name]
    deploy = MODEL if neural else 8 * (36 if name == "local" else 54)
    train = (ns["train"] + ns["extension"] * (steps == t)) * neural
    sample = ns["x"] + ns["v"] * (draws == t)
    return (
        draws * 90,
        steps,
        steps * 30,
        (1 + steps // 28) * 20 * neural,
        ranked * 90,
        lookup,
        backups,
        reads,
        averages * MODEL,
        waiting,
        saved,
        deploy,
        sample,
        train,
        buffer,
        build,
        avg,
        probe,
        rank,
        plan,
        inference / 96,
    )


def costs(aggregate, controls, env):
    yield (
        "task",
        "budget",
        "method",
        "draws",
        "updates",
        "online_rows",
        "target_rows",
        "table_inputs",
        "probe_rows",
        "backups",
        "average_pushes",
        "average_bytes",
        "buffer_bytes",
        "alternative_snapshot_bytes",
        "deploy_bytes",
        "sample_ns",
        "train_ns",
        "buffer_ns",
        "build_ns",
        "average_ns",
        "probe_ns",
        "rank_ns",
        "plan_ns",
        "infer_ns_per_state",
    )
    for key, fixed in controls.items():
        ns = {
            j: sum(aggregate[name][key][j] for name in BLIND)
            / sum(PANELS[n] for n in BLIND)
            for j in TIMERS
        }
        for method in methods():
            yield (
                *key,
                method,
                *standalone(
                    method, key[1], fixed, ns, env["panels"]["a"]["batch_bytes"]
                ),
            )


def overhead(aggregate, env):
    yield (
        "panel",
        "fits",
        "draws",
        "updates",
        "online_rows",
        "target_rows",
        "average_pushes",
        "probe_rows",
        "rank_backups",
        "table_backups",
        "gap_neural_rows",
        "gap_table_rows",
        "clones",
        "clone_ns",
        "cache_bytes",
        "seconds",
        "check_seconds",
    )
    for name, n in PANELS.items():
        info = env["panels"][name]
        jobs = n * 2
        blind = name in BLIND
        overhead = {
            "development": env["control_seconds"],
            "validation": env["validation_seconds"],
        }.get(name, 0)
        yield (
            name,
            jobs,
            jobs * 672 * 90,
            jobs * 756,
            jobs * 756 * 30,
            jobs * 560,
            jobs * 12 * 7 * 9,
            jobs * 12 * 210,
            jobs * 10 * 210,
            jobs * 2 * 90 * blind,
            jobs * 12 * 7 * 96 * blind,
            jobs * 4 * 96 * blind,
            jobs * 2,
            sum(c["copy"] for c in aggregate[name].values()),
            168 * info["batch_bytes"],
            info["seconds"],
            overhead,
        )
