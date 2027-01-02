"""Recompute 64 timed groups from the Nsight exports in each FOLDER, without writing files."""

import itertools
import json
import re
import sqlite3
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median, mode

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "training"))
from control_profile_trace import coverage

READBACKS, WARMUP, GROUPS = 72, 8, 64
UPLOAD, READBACK = (1, 560), (2, 140)  # (copyKind, bytes)
COPIES = {1: "htod", 2: "dtoh", 8: "dtod"}
API = {
    "module_load": r"cu(Module|Library)Load|cuLink",
    "graph_build": r"cuGraph(Create|Add|Instantiate|Upload|Clone)",
    "graph_update": r"cuGraphExec(NodeSetParams|\w*Update)",
    "memory": r"cu(da)?(Mem(Host)?Alloc|MemFree|Malloc|Free|MemCreate|MemMap|MemPool|MemAddress)",
    "host_wait": r"cu(Event|Stream|Ctx)Synchronize",
    "device_wait": r"cuStreamWaitEvent",
    "host_callback": r"cuLaunchHostFunc",
    "event": r"cuEvent(Create|Record|Destroy)",
    "graph_launch": r"cuGraphLaunch",
    "kernel_launch": r"cuLaunch(Kernel|Cooperative)",
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def tally(pairs):
    """Sum (name, duration in nanoseconds) pairs into calls and nanoseconds, longest first."""
    rows = defaultdict(lambda: [0, 0])
    for name, ns in pairs:
        rows[name][0] += 1
        rows[name][1] += ns
    order = sorted(rows.items(), key=lambda x: (-x[1][1], str(x[0])))
    return {str(k): {"calls": n, "ns": ns} for k, (n, ns) in order}


def symbol(short, full):
    name = full if short == "kernel" and full else short or "unknown"
    return re.sub(r"_[0-9a-f]{8}$", "", name)


def audit(path):
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        tables = {
            x
            for (x,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }

        def read(table, columns, joins="", where=""):
            table = table if table == "NVTX_EVENTS" else "CUPTI_ACTIVITY_KIND_" + table
            if table not in tables:
                return []
            return db.execute(
                f"SELECT {columns} FROM {table} e {joins} {where} ORDER BY e.start"
            ).fetchall()

        name = "LEFT JOIN StringIds s ON s.id=e.nameId"
        base = "e.start,e.end,e.globalPid,e.correlationId"
        copies = read("MEMCPY", base + ",e.graphNodeId,e.copyKind,e.bytes")
        kernels = read(
            "KERNEL",
            base + ",e.graphNodeId,s.value,d.value",
            "LEFT JOIN StringIds s ON s.id=e.shortName LEFT JOIN StringIds d ON d.id=e.demangledName",
        )
        memsets = read("MEMSET", base + ",e.graphNodeId")
        graphs = read("GRAPH_TRACE", base + ",e.graphId")
        calls = read(
            "RUNTIME", "e.start,e.end,s.value,e.correlationId,e.returnValue", name
        )
        jit = read("JIT", "e.start,e.end,s.value", name)
        overhead = read("OVERHEAD", "e.start,e.end,s.value", name)
        profiler = read("PROFILER_OVERHEAD", "e.start,e.end,s.value", name)
        compiles = read(
            "NVTX_EVENTS",
            "e.start,e.end,coalesce(e.text,s.value)",
            "LEFT JOIN StringIds s ON s.id=e.textId",
            "WHERE e.end IS NOT NULL AND coalesce(e.text,s.value) LIKE '%compil%'",
        )

    # Start after loss transfer 8 and end after transfer 72.
    marks = [x[1] for x in copies if x[5:] == READBACK]
    need(
        len(marks) == READBACKS and marks == sorted(set(marks)),
        "expected 72 ordered loss readbacks",
    )
    ends = marks[WARMUP - 1 :]
    first, last = ends[0], ends[-1]

    # Each GPU event is (start, end, PID, correlation, in_graph, label).
    events = [
        (*x[:4], bool(x[4]), "memcpy_" + COPIES.get(x[5], str(x[5]))) for x in copies
    ]
    events += [(*x[:4], bool(x[4]), symbol(*x[5:])) for x in kernels]
    events += [(*x[:4], bool(x[4]), "memset") for x in memsets]
    events += [(*x[:4], True, f"graph_{x[4]}") for x in graphs]
    need(all(x[0] <= x[1] for x in events), "invalid GPU interval")
    need(
        not any(x[0] < t < x[1] for x in events for t in (first, last)),
        "GPU work crosses the window edge",
    )
    events = [x for x in events if first <= x[0] and x[1] <= last]
    need(len({x[2] for x in events}) == 1, "expected a single process")

    # Host copies must alternate, and all other GPU work must lie inside its pair.
    host = [x for x in copies if x[5] in (1, 2) and first <= x[0] and x[1] <= last]
    need(
        [x[5:] for x in host] == [UPLOAD, READBACK] * GROUPS,
        "expected one 560B upload and 140B readback per group",
    )
    need(all(a[1] <= b[0] for a, b in itertools.pairwise(host)), "host copies overlap")
    for start, end, *_, label in events:
        if label not in ("memcpy_htod", "memcpy_dtoh"):
            i = bisect_left(ends, end) - 1
            need(
                0 <= i < GROUPS
                and host[2 * i][1] <= start
                and end <= host[2 * i + 1][0],
                f"{label} outside group {i}",
            )

    # A graph interval hides its nodes. Never mix the two granularities.
    graph_events = [x for x in events if x[4]]
    nodes = any(x[4] and first <= x[0] and x[1] <= last for x in kernels)
    coarse = any(first <= x[0] and x[1] <= last for x in graphs)
    need(coarse != nodes, "expected either graph or node granularity")

    window = [x for x in calls if first <= x[0] < last]
    need(all(x[4] == 0 for x in window), "failed CUDA call in the window")
    picked = {k: [x for x in window if re.match(p, x[2])] for k, p in API.items()}
    # Do not trust a match count alone. A launch in a different group may share the name while a complete group of GPU work is absent.
    launches = {x[3]: bisect_right(ends, x[0]) - 1 for x in picked["graph_launch"]}
    traced = Counter(x[3] for x in graph_events)
    need(
        len(launches) == len(picked["graph_launch"])
        and launches.keys() == traced.keys(),
        "graph launch without matching GPU work",
    )
    need(nodes or set(traced.values()) == {1}, "expected one interval per graph launch")

    def per_group(rows):
        counts = Counter(bisect_right(ends, x[0]) - 1 for x in rows)
        return [counts[i] for i in range(GROUPS)]

    def waits(rows):
        counts = per_group(rows)
        usual = mode(counts)
        extra = {i: n - usual for i, n in enumerate(counts) if n > usual}
        return {
            "calls": len(rows),
            "usual_per_group": usual,
            "extra": sum(extra.values()),
            "extra_groups": extra,
        }

    def during(rows):
        return tally((x[2], x[1] - x[0]) for x in rows if x[1] > first and x[0] < last)

    launch_counts = per_group(picked["graph_launch"])
    need(
        launch_counts[0] > 0 and len(set(launch_counts)) == 1,
        "graph launches vary by group",
    )
    groups = sorted(b - a for a, b in itertools.pairwise(ends))
    signatures = [Counter() for _ in range(GROUPS)]
    for start, end, _, correlation, _, label in graph_events:
        i = bisect_right(ends, start) - 1
        need(0 <= i < GROUPS and end <= ends[i + 1], "graph event across groups")
        need(launches[correlation] == i, "launch and execution in different groups")
        signatures[i][label] += 1
    need(
        all(sig == signatures[0] for sig in signatures),
        "graph activities vary by group",
    )
    busy, _ = coverage(x[:2] for x in events)
    total = sum(x[1] - x[0] for x in events)
    return {
        "granularity": "node" if nodes else "graph",
        "span_ns": last - first,
        "group_ns": {"median": median(groups), "min": groups[0], "max": groups[-1]},
        "graph_launches": {"total": len(launches), "per_group": launch_counts[0]},
        # Graph intervals include internal gaps, so only node traces give busy time.
        "gpu": {
            "busy_ns" if nodes else "covered_ns": busy,
            "uncovered_ns": last - first - busy,
            "overlap_ns": total - busy,
            "graph_union_ns": coverage(x[:2] for x in graph_events)[0],
            "graph_events": len(graph_events),
            "other_events": len(events) - len(graph_events),
        },
        # With graph granularity, each graph is one row and its operators are hidden.
        "operators": tally((x[5], x[1] - x[0]) for x in events),
        # Host time overlaps GPU time and must not be added to it.
        "host_not_additive": {
            k: tally((x[2], x[1] - x[0]) for x in v) for k, v in picked.items()
        },
        "host_waits": waits(picked["host_wait"]),
        "device_waits": waits(picked["device_wait"]),
        "compilation": {
            "jit": during(jit),
            "nvtx": during(compiles),
            "overhead": during(overhead),
        },
        "outside_window": {
            k: sum(bool(re.match(API[k], x[2])) for x in calls) - len(picked[k])
            for k in ("module_load", "graph_build", "memory")
        },
        "profiler_overhead": during(profiler),
    }


def summarize(graph, nodes, arms=("jax", "rust")):
    need(len(arms) >= 2 and len(arms) == len(set(arms)), "expected distinct arms")
    need(all(re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in arms), "invalid arm")
    result = {}
    for detail, folder in (("graph", graph), ("node", nodes)):
        reports = {name: audit(folder / f"{name}.sqlite") for name in arms}
        for name, record in reports.items():
            need(record["granularity"] == detail, "unexpected trace granularity")
            if detail == "node":
                need(
                    record["graph_launches"] == result["graph"][name]["graph_launches"],
                    "graph counts disagree",
                )
        result[detail] = reports
    return result


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("graph", type=Path)
    cli.add_argument("nodes", type=Path)
    cli.add_argument("--arms", nargs="+", default=["jax", "rust"])
    options = cli.parse_args()
    reports = summarize(options.graph, options.nodes, options.arms)
    print(json.dumps(reports, indent=2, sort_keys=True))
