"""Price each standalone method and the paired harness separately."""

import gzip
from collections import Counter

from coverage_data import (
    BLIND,
    CUTS,
    NET_TIMERS,
    PANELS,
    TABLE_TIMERS,
    TABLES,
    TASKS,
    TIMING,
    e,
    length,
    network_order,
    require,
    table_order,
)
from effects import neural

TIMER_KEYS = (
    *(("draw", rank, count) for rank in (1, 2, 3) for count in CUTS),
    *((t, path, name) for t, path in table_order() for name in TABLE_TIMERS),
    *(
        (t, path, gate, name)
        for t, path, gate in network_order()
        for name in NET_TIMERS
    ),
)
MODEL = e.data.MODEL.size


def times(folder, panel):
    result = {task: Counter() for task in TASKS}
    with gzip.open(folder / f"{panel}.time.gz", "rb") as stream:
        for task in TASKS:
            for _ in range(PANELS[panel]):
                ns = dict(
                    zip(TIMER_KEYS, e.records.numbers(stream, TIMING), strict=True)
                )
                for t, path, gate in network_order():
                    require(
                        ns[t, path, gate, "fit"] > 0
                        and (ns[t, path, gate, "infer_F"] > 0) == (panel in BLIND),
                        "training or inference timer",
                    )
                result[task].update(ns)
        require(not stream.read(1), "extra timers")
    return result


def sampling(ns, path, t):
    visible = int(path[1])
    count = length(path, t)[1] // visible
    return sum(ns["draw", slot, count] for slot in range(1, visible + 1))


def costs(aggregate, controls, env):
    yield (
        "task",
        "budget",
        "path",
        "target",
        "method",
        "rule",
        "draws",
        "updates",
        "online_rows",
        "target_rows",
        "backups",
        "planning_backups",
        "pushes",
        "state_bytes",
        "replay_bytes",
        "deploy_bytes",
        "sample_ns",
        "fit_ns",
        "bookkeeping_ns",
        "plan_ns",
        "infer_ns_per_state",
    )
    meta = env["panels"]["a"]
    for task in TASKS:
        ns = {
            key: sum(aggregate[p][task][key] for p in BLIND)
            / sum(PANELS[p] for p in BLIND)
            for key in TIMER_KEYS
        }
        for t, path, gate in network_order():
            steps, distinct = length(path, t)
            for method, rule in neural(path, gate, controls, (task, t)).items():
                avg = 0.0
                slots = pushes = 0
                if rule == "W":
                    avg = ns[t, path, gate, "ring"] + ns[t, path, gate, "recent"]
                    slots = 5
                    pushes = 4
                elif rule != "F":
                    avg = ns[t, path, gate, "average_" + rule]
                    slots = 1
                    pushes = 9
                state = (4 + slots) * MODEL + 90 * 8 + 30
                replay = distinct * meta["batch_bytes"] if path.startswith("R") else 0
                yield (
                    task,
                    t,
                    path,
                    gate,
                    method,
                    rule,
                    30 * distinct,
                    steps,
                    30 * steps,
                    20 * (1 + steps // 28),
                    20 * steps,
                    0,
                    pushes,
                    state,
                    replay,
                    MODEL,
                    sampling(ns, path, t),
                    ns[t, path, gate, "fit"],
                    avg,
                    0,
                    ns[t, path, gate, "infer_" + rule] / 96,
                )
        for t, path in table_order():
            distinct = length(path, t)[1]
            for method in TABLES:
                pooled = method == "pooled"
                extra = method == "quadratic"
                build = (
                    ns[t, path, "build"]
                    + ns[t, path, "merge" if pooled else "complete"]
                )
                plan = (
                    ns[t, path, "pool" if pooled else "plan"]
                    + extra * ns[t, path, "quadratic"]
                )
                state = meta["table_bytes"] + (18 if pooled else 90) * 24 + extra * 432
                deploy = {"local": 288, "quadratic": 432, "pooled": 144}[method]
                yield (
                    task,
                    t,
                    path,
                    "-",
                    method,
                    "-",
                    30 * distinct,
                    0,
                    0,
                    0,
                    0,
                    18 if pooled else 90,
                    0,
                    state,
                    0,
                    deploy,
                    sampling(ns, path, t),
                    0,
                    build,
                    plan,
                    ns[t, path, "infer_" + method] / 96,
                )


def workload():
    tapes = sum(672 // k for k in (1, 2, 3))
    steps = 5 * 672
    pushes = 5 * 2 * 9 * 7
    clones = 0
    for t, path, _ in network_order():
        pushes += 4
        if path.startswith("R"):
            extra = t - length(path, t)[1]
            steps += extra
            pushes += 7 * extra // (t // 12)
            clones += 1
    return tapes, steps, pushes, clones


def overhead(aggregate, env):
    yield (
        "panel",
        "jobs",
        "draws",
        "tuning_labels",
        "updates",
        "online_rows",
        "target_rows",
        "backups",
        "table_inputs",
        "table_backups",
        "pushes",
        "anchor_rows",
        "gap_rows",
        "clones",
        "clone_ns",
        "tape_bytes",
        "seconds",
        "check_seconds",
    )
    tapes, steps, pushes, clones = workload()
    table_reads = sum(length(path, t)[1] * 30 for t, path in table_order())
    for name, n in PANELS.items():
        info = env["panels"][name]
        jobs = n * 2
        clone_ns = sum(
            totals[t, path, gate, "fork"]
            for totals in aggregate[name].values()
            for t, path, gate in network_order()
        )
        sec = {
            "development": env["control_seconds"],
            "validation": env["validation_seconds"],
        }.get(name, 0.0)
        yield (
            name,
            jobs,
            jobs * tapes * 30,
            jobs * 60480 * (name == "development"),
            jobs * steps,
            jobs * steps * 30,
            jobs * (5 + steps // 28) * 20,
            jobs * steps * 20,
            jobs * table_reads,
            jobs * 10 * 108,
            jobs * pushes,
            jobs * 208 * 30,
            jobs * 208 * 96 * (name in BLIND),
            jobs * clones,
            clone_ns,
            tapes * info["batch_bytes"],
            info["seconds"],
            sec,
        )
