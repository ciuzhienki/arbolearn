"""Audit one Nsight node export, run as inspect_prefix.py FILE.sqlite MODEL ARM [PITCH ALIGNMENT GRAIN]."""

import hashlib
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path
from statistics import median

from four import FOUR
from wide import WIDE, window_requests

sys.path.insert(0, str(Path.cwd() / "crates/bench/compare/training"))
from control_profile_trace import summarize_trace


def expected(model, arm):
    plan = WIDE if model in WIDE.panels else FOUR
    if arm not in plan.arms:
        raise ValueError("unknown arm")
    n, inputs, outputs, requests = plan.panels[model]
    rows = []
    for active in requests:
        whole, tail = divmod(active, n)
        rows.extend(([n] * whole + ([tail] if tail else [])) * 7)
    if arm == "dense":
        rows = [n] * len(rows)
    return [(m * inputs * 4, (m if arm == "prefix" else n) * outputs * 4) for m in rows]


def transfers(db, requests):
    copies = iter(
        db.execute(
            "SELECT start,end,copyKind,bytes,streamId FROM CUPTI_ACTIVITY_KIND_MEMCPY "
            "WHERE copyKind IN (1,2) ORDER BY start"
        )
    )
    kernels = iter(
        db.execute(
            "SELECT start,end,graphNodeId,streamId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
        )
    )
    node = next(kernels, None)
    previous, reference = -1, None
    host_streams, gpu_streams = set(), set()
    intervals = Counter()
    for i, (up, down) in enumerate(requests):
        h, d = next(copies, None), next(copies, None)
        if not h or not d or h[2:4] != (1, up) or d[2:4] != (2, down):
            raise ValueError(
                f"wrong copy in replay {i}: expected {up}, {down}, got {h}, {d}"
            )
        if not previous <= h[0] <= h[1] <= d[0] <= d[1]:
            raise ValueError("overlapping input, output or previous request")
        if i:
            intervals["between_ns"] += h[0] - previous
        previous = d[1]
        host_streams.update((h[-1], d[-1]))
        graph = Counter()
        start = end = None
        while node and node[0] < d[0]:
            a, b, graph_id, stream = node
            if not h[1] <= a <= b <= d[0] or not graph_id:
                raise ValueError(f"kernel outside requested graph at replay {i}")
            graph[graph_id] += 1
            start = a if start is None else start
            end = max(end or b, b)
            gpu_streams.add(stream)
            node = next(kernels, None)
        if not graph or (reference is not None and graph != reference):
            raise ValueError(f"missing or changed graph at replay {i}")
        intervals["before_graph_ns"] += start - h[1]
        intervals["graph_span_ns"] += end - start
        intervals["after_graph_ns"] += d[0] - end
        reference = graph
    if node or next(copies, None):
        raise ValueError("unmatched range tail")
    return len(host_streams | gpu_streams), intervals


def read_waits(db, commands, graphs):
    query = (
        "SELECT a.start,a.end,a.globalTid"
        + commands
        + "JOIN CUPTI_ACTIVITY_KIND_SYNCHRONIZATION e ON e.correlationId=a.correlationId "
        "WHERE e.syncType=1 AND s.value LIKE 'cuEventSynchronize%'"
    )
    waits = list(db.execute(query + " ORDER BY a.start"))
    if len(waits) <= len(graphs):
        return waits, 0
    # Count unpaired waits only on the submitting thread between upload and launch.
    columns = db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_SYNCHRONIZATION)")
    if not any(c[1] == "eventSyncId" for c in columns):
        raise ValueError("unclassified event wait")
    unmatched = set(db.execute(query + " AND e.eventSyncId=4294967295"))
    uploads = db.execute(
        "SELECT a.end,a.globalTid"
        + commands
        + "JOIN CUPTI_ACTIVITY_KIND_MEMCPY d ON d.correlationId=a.correlationId "
        "WHERE d.copyKind=1 AND s.value LIKE 'cuMemcpy%' ORDER BY a.start"
    )
    extra = set()
    for (end, thread), graph in zip(uploads, graphs, strict=True):
        for wait in unmatched:
            if end <= wait[0] <= wait[1] <= graph[2] and thread == wait[2] == graph[4]:
                extra.add(wait)
    selected = [x for x in waits if x not in extra]
    if len(waits) - len(extra) != len(selected):
        raise ValueError("duplicate pre-launch wait")
    return selected, sum(end - start for start, end, _ in extra)


def queue(db, launches, *, include_extra=False):
    """Match CPU submissions to GPU activity by correlation ID inside a serialized probe."""
    names = {
        x for (x,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if table not in names:
            continue
        commands = f" FROM {table} a JOIN StringIds s ON a.nameId=s.id "
        graphs = list(
            db.execute(
                "SELECT min(k.start),max(k.end),a.start,a.end,a.globalTid"
                + commands
                + "JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId=a.correlationId "
                "WHERE s.value LIKE 'cuGraphLaunch%' GROUP BY a.correlationId ORDER BY a.start"
            )
        )
        if not graphs:
            continue
        downloads = db.execute(
            "SELECT d.start,d.end,a.start,a.end,a.globalTid"
            + commands
            + "JOIN CUPTI_ACTIVITY_KIND_MEMCPY d ON d.correlationId=a.correlationId "
            "WHERE d.copyKind=2 AND s.value LIKE 'cuMemcpy%' ORDER BY a.start"
        )
        waits, extra_ns = read_waits(db, commands, graphs)
        if len(graphs) != launches:
            raise ValueError("missing correlated launch")
        spans, gaps, leads, fences, tails = [], [], [], [], []
        waiting = 0
        previous = -1
        for g, d, e in zip(graphs, downloads, waits, strict=True):
            if not (
                previous <= g[2] <= g[3] <= d[2] <= d[3] <= e[0] <= e[1]
                and g[0] <= g[1] <= d[0] <= d[1] <= e[1]
                and g[4] == d[4]
            ):
                raise ValueError("inconsistent host and GPU event order")
            previous = e[1]
            spans.append(g[1] - g[0])
            gaps.append(d[2] - g[3])
            leads.append(g[1] - d[3])
            waiting += e[0] < g[1]
            fences.append(e[1] - e[0])
            tails.append(e[1] - d[1])
        return {
            "replays": launches,
            "queued_before_end": sum(v > 0 for v in leads),
            "wait_before_end": waiting,
            "graph_ns": median(spans),
            "submission_gap_ns": median(gaps),
            "copy_lead_ns": median(leads),
            "event_wait_ns": median(fences),
            "after_download_ns": median(tails),
            **({"prelaunch_wait_ns": extra_ns} if include_extra else {}),
        }
    raise ValueError("no correlated CUDA API rows")


def tails(db, model):
    """Bound the physical copy time available on partial replays in the wide study."""
    n, inputs, outputs, _ = WIDE.panels[model]
    # Trace order is identical even when every input was padded.
    copies = db.execute(
        "SELECT end-start,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=2 ORDER BY start"
    )
    calls = unused = duration = 0
    for (up, _), (ns, downloaded) in zip(expected(model, "write"), copies, strict=True):
        rows = up // (inputs * 4)
        if rows < n:
            calls += 1
            unused += downloaded - rows * outputs * 4
            duration += ns
    return {
        "tail_replays": calls,
        "unused_dtoh_bytes": unused,
        "tail_dtoh_ns": duration,
    }


def inspect(path, model, arm, layout=None):
    if layout is None:
        requests = expected(model, arm)
    else:
        requests = list(window_requests(model, arm, layout, expected(model, "write")))
    report = summarize_trace(path)
    launches = sum(
        v["calls"] for n, v in report["api"].items() if n.startswith("cuGraphLaunch")
    )
    if launches != len(requests):
        raise ValueError("unexpected CUDA graph launch count")
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        streams, intervals = transfers(db, requests)
        submission = queue(db, launches, include_extra=model in WIDE.panels)
        suffix = tails(db, model) if model in WIDE.panels else {}
    if layout:
        log = path.with_suffix(".log")
        if log.exists():
            records = [
                line.split("prefix_layout ", 1)[1]
                for line in log.read_text().splitlines()
                if "prefix_layout " in line
            ]
            if records != [f"{model} {layout}"]:
                raise ValueError("profile layout differs from the timing run")
        suffix.update(pitch_bytes=layout[0], alignment=layout[1], drop_rows=layout[2])
    accounted = sum(intervals.values()) + sum(
        x["ns"] for x in report["transfers"].values()
    )
    if accounted != round(report["gpu_span_ms"] * 1e6):
        raise ValueError("unaccounted GPU time")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "model": model,
        "arm": arm,
        "sha256": digest,
        "launches": launches,
        "streams": streams,
        "queue": submission,
        "intervals": dict(intervals),
        "tails": suffix,
        "kernel_ns": round(report["kernels"]["total_ms"] * 1e6),
        "kernels": report["kernels"]["calls"],
        "synchronization": {
            name: v["calls"] for name, v in (report["synchronization"] or {}).items()
        },
        "api": {name: v["calls"] for name, v in report["api"].items()},
        "transfers": report["transfers"],
    }


if __name__ == "__main__":
    layout = list(map(int, sys.argv[4:])) or None
    print(
        json.dumps(inspect(Path(sys.argv[1]), *sys.argv[2:4], layout), sort_keys=True)
    )
