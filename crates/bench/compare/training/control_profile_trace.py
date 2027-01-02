"""Read heap profiles, CUDA traces and optional device clock samples."""

import math
import re
import sqlite3
import statistics
import sys
import threading
import time
from collections import defaultdict
from contextlib import closing, contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "crates/device/bench"))

from _isolated import sm_clock


def heap_header(line):
    # The heap header gives live counts and bytes, then cumulative figures.
    match = re.match(r"^heap profile:\s+(\d+):\s+(\d+)\s+\[\s*(\d+):\s+(\d+)\]", line)
    if not match:
        raise ValueError("invalid heap profile header")
    return dict(
        zip(
            ("live_objects", "live_bytes", "allocated_objects", "allocated_bytes"),
            map(int, match.groups()),
            strict=True,
        )
    )


def heap_snapshot(prefix, index):
    path = Path(f"{prefix}.{index:04}.heap")
    with path.open(encoding="utf-8") as report:
        return heap_header(report.readline())


@contextmanager
def clock_samples(enabled):
    """Sample from the profiler parent without a CUDA context in the worker."""
    with sm_clock(enabled) as read_clock:
        if read_clock is None:
            yield None
            return
        done = threading.Event()
        samples = []

        def poll():
            while not done.wait(0.01):
                before = time.time_ns()
                mhz = read_clock()
                after = time.time_ns()
                if mhz and before <= after:
                    samples.append((before, after, mhz))

        worker = threading.Thread(target=poll)
        worker.start()
        try:
            yield samples
        finally:
            done.set()
            worker.join()


def kernel_clocks(db, samples, *, whole_graph=False):
    """Keep only reads wholly inside the selected device activity range."""
    if samples is None:
        return None
    return _activity_clocks(db, samples, _graph_ranges(db)[0] if whole_graph else None)


def _activity_clocks(db, samples, ranges):
    if (
        samples is None
        or not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='TARGET_INFO_SESSION_START_TIME'"
        ).fetchone()
    ):
        return None
    starts = list(db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME"))
    if len(starts) != 1 or not starts[0][0]:
        return None
    origin = starts[0][0]
    if ranges is None:
        first, last = db.execute(
            "SELECT min(start),max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ).fetchone()
        if first is None or last is None:
            return None
    elif ranges:
        first, last = ranges[0][0], max(end for _, end in ranges)
    else:
        return None
    start, stop = origin + first, origin + last
    return [
        {"ms": (b - start) / 1e6, "sm_mhz": mhz}
        for a, b, mhz in samples
        if start <= a <= b <= stop
    ]


def coverage(intervals):
    """Union of active intervals and the gaps between them in nanoseconds."""
    end = None
    covered = 0
    gaps = []
    for start, stop in sorted(intervals):
        if stop < start:
            raise ValueError("invalid trace interval")
        if end is not None and start > end:
            gaps.append(start - end)
        if end is None or end < stop:
            covered += stop - start if end is None else stop - max(start, end)
            end = stop
    return covered, gaps


def distribution(durations):
    ordered = sorted(durations)
    return {
        "calls": len(ordered),
        "total_ms": sum(ordered) / 1e6,
        "median_us": statistics.median(ordered) / 1e3 if ordered else None,
        "p95_us": ordered[math.ceil(len(ordered) * 0.95) - 1] / 1e3
        if ordered
        else None,
        "max_us": ordered[-1] / 1e3 if ordered else None,
    }


API_GROUPS = {
    "launch": r"Launch(Kernel|Cooperative)|GraphLaunch",
    "host_callback": r"LaunchHost|AddCallback",
    "synchronize": r"Synchronize|WaitEvent|WaitValue",
    "allocate": r"Mem(Host)?(Alloc|Free|Create|Release|Map|Unmap)|HostAlloc|Malloc|Free",
    "copy": r"Memcpy|Memset",
    "module": r"ModuleLoad|ModuleUnload|LibraryLoad|Link(Create|Complete)",
}


def allocation_events(db):
    """Net allocations visible to the driver, by CUDA memory kind.

    A range export can collapse earlier allocations to timestamp zero.
    Fold simultaneous events before taking the maximum.
    The trace cannot see allocations inside Burn or XLA pools.
    """
    labels = {
        0: "pageable",
        1: "pinned",
        2: "device",
        3: "array",
        4: "managed",
        5: "device_static",
        6: "managed_static",
    }
    totals = {}
    for start, kind, allocated, freed, unknown in db.execute(
        """SELECT start, memKind,
           SUM(CASE WHEN memoryOperationType=0 AND bytes>=0 THEN bytes ELSE 0 END),
           SUM(CASE WHEN memoryOperationType=1 AND bytes>=0 THEN bytes ELSE 0 END),
           SUM(CASE WHEN memoryOperationType IN (0,1) AND bytes>=0 THEN 0 ELSE 1 END)
           FROM CUDA_GPU_MEMORY_USAGE_EVENTS
           GROUP BY start,memKind ORDER BY start"""
    ):
        entry = totals.setdefault(
            labels.get(kind, str(kind)),
            {
                "initial_bytes": 0,
                "allocated_bytes": 0,
                "freed_bytes": 0,
                "peak_bytes": 0,
                "final_bytes": 0,
                "complete": True,
            },
        )
        current = entry["final_bytes"] + allocated - freed
        if start == 0:
            entry["initial_bytes"] = current
        else:
            entry["allocated_bytes"] += allocated
            entry["freed_bytes"] += freed
        entry["final_bytes"] = current
        if unknown or current < 0:
            entry["complete"] = False
        entry["peak_bytes"] = max(entry["peak_bytes"], current)
    for entry in totals.values():
        if not entry["complete"]:
            # A partial capture is not evidence of zero memory use.
            entry["peak_bytes"] = entry["final_bytes"] = None
    return totals


def _columns(db, table):
    return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}


def kernel_events(db, *, stream=False):
    """Keep stable short names, resolving unqualified 'kernel' when possible.

    Nsight can shorten a vendor symbol to 'kernel' or omit the full name.
    Never drop an unresolved event in a join.
    """
    fields = "k.start,k.end," + ("k.streamId," if stream else "")
    name, lookup = "s.value", ""
    if "demangledName" in _columns(db, "CUPTI_ACTIVITY_KIND_KERNEL"):
        name = (
            "CASE WHEN s.value='kernel' THEN COALESCE(d.value,s.value) ELSE s.value END"
        )
        lookup = " LEFT JOIN StringIds d ON s.value='kernel' AND k.demangledName=d.id"
    for row in db.execute(
        "SELECT " + fields + name + " FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        "LEFT JOIN StringIds s ON k.shortName=s.id" + lookup + " ORDER BY k.start"
    ):
        if not row[-1]:
            raise ValueError("unnamed kernel in CUDA trace")
        yield row


def _graph_nodes(db):
    """A node can execute many times. Older exporters omit the identifiers."""
    nodes = {}
    for kind in ("KERNEL", "MEMCPY", "MEMSET"):
        table = "CUPTI_ACTIVITY_KIND_" + kind
        if "graphNodeId" in _columns(db, table):
            count, unique = db.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT graphNodeId) FROM {table} "
                "WHERE graphNodeId IS NOT NULL AND graphNodeId != 0"
            ).fetchone()
            nodes[kind.lower()] = {"calls": count, "distinct_ids": unique}
    return nodes or None


def _synchronization(db):
    """CUPTI wait intervals can overlap CUDA API calls and device activity."""
    table = "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION"
    columns = _columns(db, table)
    if not columns:
        return None
    by_type = defaultdict(list)
    field = "syncType" if "syncType" in columns else "NULL"
    for a, b, kind in db.execute(f"SELECT start,end,{field} FROM {table}"):
        if b < a:
            raise ValueError("invalid synchronization interval")
        label = {1: "event", 2: "stream_wait_event", 3: "stream", 4: "context"}.get(
            kind, "unknown" if kind is None else str(kind)
        )
        by_type[label].append(b - a)
    return {k: distribution(v) for k, v in sorted(by_type.items())}


def _api_activity(db, tables):
    intervals = []
    names = defaultdict(list)
    groups = {k: [] for k in (*API_GROUPS, "other")}
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if table not in tables:
            continue
        for a, b, name in db.execute(
            f"SELECT start,end,value FROM {table} LEFT JOIN StringIds ON nameId=id"
        ):
            if not name:
                raise ValueError("unnamed CUDA API call in trace")
            intervals.append((a, b))
            names[name].append(b - a)
    if not intervals:
        raise ValueError("expected CUDA API activity in the measured range")
    for name, durations in names.items():
        group = next(
            (k for k, pat in API_GROUPS.items() if re.search(pat, name)), "other"
        )
        groups[group].extend(durations)
    api_time, gaps = coverage(intervals)
    return {
        "host_api_busy_ms": api_time / 1e6,
        "host_api_gaps": distribution(gaps),
        "host_gaps_over_500us": distribution(n for n in gaps if n > 500_000),
        "api_groups": {k: distribution(v) for k, v in groups.items()},
        "api": {k: distribution(v) for k, v in sorted(names.items())},
    }


def _graph_ranges(db):
    """Prove the capture boundary when Nsight exports pre-capture graphs.

    The serial control worker submits graphs in execution order. A GPU
    interval can begin before its asynchronous launch returns.
    """
    table = "CUPTI_ACTIVITY_KIND_GRAPH_TRACE"
    columns = _columns(db, table)
    if not columns:
        return [], None
    field = "correlationId" if "correlationId" in columns else "NULL"
    rows = list(db.execute(f"SELECT start,end,{field} FROM {table} ORDER BY start"))
    # Leave ordinary range exports and legacy schemas unchanged.
    if not rows or (isinstance(rows[0][0], int) and rows[0][0] >= 0):
        return [(a, b) for a, b, _ in rows], None

    def valid_interval(start, end):
        return isinstance(start, int) and isinstance(end, int) and start <= end

    excluded = []
    captured = {}
    seen = set()
    for start, end, key in rows:
        if not valid_interval(start, end) or start < 0 <= end:
            raise ValueError("invalid graph interval at capture boundary")
        if not isinstance(key, int) or key <= 0 or key in seen:
            raise ValueError("missing or duplicate graph correlation")
        seen.add(key)
        if end < 0:
            excluded.append((start, end))
        else:
            captured[key] = (start, end)

    launches = {}
    for api in ("CUPTI_ACTIVITY_KIND_DRIVER", "CUPTI_ACTIVITY_KIND_RUNTIME"):
        columns = _columns(db, api)
        if not columns:
            continue
        field = "a.correlationId" if "correlationId" in columns else "NULL"
        for start, end, key, name in db.execute(
            f"SELECT a.start,a.end,{field},s.value FROM {api} a "
            "LEFT JOIN StringIds s ON s.id=a.nameId"
        ):
            if not re.fullmatch(
                r"(?:cu|cuda)GraphLaunch(?:_ptsz)?(?:_v\d+)?", name or ""
            ):
                if key in seen:
                    raise ValueError("graph correlation matches a different CUDA API")
                continue
            if not isinstance(key, int) or key not in captured or key in launches:
                raise ValueError("unmatched or duplicate graph launch correlation")
            if not valid_interval(start, end) or not 0 <= start <= captured[key][0]:
                raise ValueError("graph launch outside the measured interval")
            launches[key] = start
    if not captured or sorted(launches, key=launches.get) != list(captured):
        raise ValueError("expected a matching launch for each captured graph")
    return list(captured.values()), {
        "reason": "before_capture",
        "matched_by": "correlationId",
        "first_start_ns": excluded[0][0],
        "last_end_ns": max(end for _, end in excluded),
        **distribution(end - start for start, end in excluded),
    }


def _external_refreshes(db, kernels, ranges):
    """Allow only standalone input refreshes before launches on this stream."""
    if any(not name.startswith("refresh_kernel_") for _, _, name in kernels):
        raise ValueError("unexpected kernels outside recording")
    tracked = (_graph_nodes(db) or {}).get("kernel")
    if not tracked or tracked["calls"]:
        raise ValueError("cannot establish that refreshes are outside the graph")
    # The control worker is serial. Neither an overlap nor a trailing
    # kernel can be staging inputs for the next measured launch.
    envelopes = iter(ranges)
    window = next(envelopes, None)
    for start, end, _ in sorted(kernels):
        while window and window[1] <= start:
            window = next(envelopes, None)
        if not window or end > window[0]:
            raise ValueError("refresh must precede a separate graph interval")

    # Some exports leave graphNodeId NULL for ordinary kernels. Require
    # a direct launch with the same CUPTI correlation ID in that case.
    table = "CUPTI_ACTIVITY_KIND_KERNEL"
    if not db.execute(
        f"SELECT 1 FROM {table} WHERE graphNodeId IS NULL LIMIT 1"
    ).fetchone():
        return
    if "correlationId" not in _columns(db, table):
        raise ValueError("missing correlation for an unclassified refresh")
    launches = set()
    for api in ("CUPTI_ACTIVITY_KIND_DRIVER", "CUPTI_ACTIVITY_KIND_RUNTIME"):
        if {"correlationId", "nameId"} <= _columns(db, api):
            for key, name in db.execute(
                f"SELECT a.correlationId, s.value FROM {api} a JOIN StringIds s ON s.id=a.nameId"
            ):
                if re.fullmatch(
                    r"(?:cu|cuda)LaunchKernel(?:ExC?)?(?:_ptsz|_v\d+)?", name or ""
                ):
                    launches.add(key)
    for (key,) in db.execute(
        f"SELECT correlationId FROM {table} WHERE graphNodeId IS NULL"
    ):
        if not key or key not in launches:
            raise ValueError("missing direct launch for an unclassified refresh")


def summarize_trace(path, samples=None, *, whole_graph=False):
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        tables = {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        allocations = (
            allocation_events(db) if "CUDA_GPU_MEMORY_USAGE_EVENTS" in tables else None
        )
        prefix = "CUPTI_ACTIVITY_KIND_"
        if "StringIds" not in tables:
            raise ValueError("trace contains no symbols")
        kernels = []
        ranges = []
        excluded = None
        if prefix + "KERNEL" in tables:
            kernels = list(kernel_events(db))
        if whole_graph:
            ranges, excluded = _graph_ranges(db)
            if not ranges:
                raise ValueError("expected whole CUDA graphs without node activity")
            if kernels:
                _external_refreshes(db, kernels, ranges)
        elif not kernels or (
            prefix + "GRAPH_TRACE" in tables
            and db.execute(
                "SELECT 1 FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE LIMIT 1"
            ).fetchone()
        ):
            raise ValueError(
                "expected CUDA node activity, use --whole-graph for graph intervals"
            )
        api = _api_activity(db, tables)
        sync = _synchronization(db)
        nodes = None if whole_graph else _graph_nodes(db)
        clocks = _activity_clocks(db, samples, ranges if whole_graph else None)
        copies = {}
        gpu = ranges.copy() + [(a, b) for a, b, _ in kernels]
        for kind in ("MEMCPY", "MEMSET"):
            if prefix + kind not in tables:
                continue
            mode = "copyKind" if kind == "MEMCPY" else "-1"
            for a, b, direction, size in db.execute(
                f"SELECT start,end,{mode},bytes FROM {prefix}{kind}"
            ):
                if size is None or size < 0:
                    raise ValueError("invalid CUDA transfer size")
                gpu.append((a, b))
                label = {-1: "memset", 1: "htod", 2: "dtoh", 8: "dtod"}.get(
                    direction, str(direction)
                )
                data = copies.setdefault(label, {"calls": 0, "bytes": 0, "ns": 0})
                data["calls"] += 1
                data["bytes"] += size
                data["ns"] += b - a
    if excluded and any(a < 0 for a, _ in gpu):
        raise ValueError("unexpected pre-capture GPU activity outside graphs")
    span = max(b for _, b in gpu) - min(a for a, _ in gpu)
    active, idle = coverage(gpu)
    result = {
        "gpu_span_ms": span / 1e6,
        "transfers": copies,
        "driver_memory": allocations,
        "synchronization": sync,
        **api,
    }
    # A graph interval includes gaps and cannot establish GPU busy time.
    if whole_graph:
        if excluded:
            result["excluded_graphs"] = excluded
        if kernels:
            result["external"] = distribution(b - a for a, b, _ in kernels)
        return dict(
            result, graph_clocks=clocks, graphs=distribution(b - a for a, b in ranges)
        )
    symbols = defaultdict(list)
    for a, b, name in kernels:
        symbols[name].append(b - a)
    return dict(
        result,
        graph_nodes=nodes,
        kernel_clocks=clocks,
        gpu_busy_ms=active / 1e6,
        gpu_idle=distribution(idle),
        kernels=distribution(b - a for a, b, _ in kernels),
        kernel_breakdown={
            k: distribution(v)
            for k, v in sorted(symbols.items(), key=lambda pair: -sum(pair[1]))
        },
    )
