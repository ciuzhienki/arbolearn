"""Summarize an isolated Nsight CUDA capture in integer nanoseconds."""

import argparse
import json
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import NamedTuple


class Event(NamedTuple):
    start: int
    end: int
    stream: tuple | None
    submission: tuple | None
    graph: bool | None
    kind: str
    symbol: str | None


def _demangled_kernel(signature):
    # The return type can have nested templates, as in std::enable_if<...>::type.
    depth = 0
    prefix = []
    for char in signature:
        if char == "<":
            depth += 1
        elif char == ">" and depth:
            depth -= 1
        elif not depth:
            if char == "(":
                break
            prefix.append(char)
    words = "".join(prefix).split()
    return words[-1] if words and not depth else ""


def _symbol(short, full):
    # Some versions shorten internal::gemvx::kernel to just kernel.
    if not short:
        raise ValueError("missing kernel symbol")
    if short == "kernel" and full:
        name = _demangled_kernel(full)
    else:
        name = short.partition("<")[0].removeprefix("void ").strip()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_:]*", name):
        return "unclassified"
    return re.sub(r"_[0-9a-fA-F]{8,}$", "", name)


def _family(symbol):
    # A fused reduction may also implement several unrelated operations.
    name = symbol.casefold()
    if "fusion" in name:
        return "fused_reduction" if "reduce" in name else "fusion"
    if "reduce" in name or "reduction" in name:
        return "reduction"
    if "gemm" in name or "gemv" in name:
        return "gemm_gemv"
    for prefix, family in (
        ("matmul_entry", "cube_matmul"),
        ("matmul_naive", "cube_matmul"),
        ("step_kernel", "adam"),
        ("guard", "gradient_check"),
        ("activation", "activation"),
        ("bias_relu", "activation"),
        ("selected_huber", "huber"),
        ("first_kernel", "root"),
        ("refresh_kernel", "refresh"),
        ("slice_assign_kernel", "slice_assign"),
        ("full_kernel", "fill"),
    ):
        if name == prefix or name.startswith(prefix + "_"):
            return family
    if name.startswith(("kernel_scalar_", "kernel_binop_", "mask_fill_", "unary_")):
        return "elementwise"
    return "unclassified"


def _events(db, kind, devices):
    table = "CUPTI_ACTIVITY_KIND_" + kind
    columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
    if not columns:
        return
    optional = (
        "globalPid",
        "deviceId",
        "contextId",
        "streamId",
        "correlationId",
        "graphNodeId",
    )
    fields = [f"e.{col}" if col in columns else "NULL" for col in optional]
    joins = ""
    if kind == "KERNEL":
        joins = " LEFT JOIN StringIds s ON e.shortName=s.id"
        fields.append("s.value")
        if "demangledName" in columns:
            joins += (
                " LEFT JOIN StringIds d ON s.value='kernel' AND e.demangledName=d.id"
            )
            fields.append("d.value")
        else:
            fields.append("NULL")
    elif kind == "MEMCPY" and "copyKind" in columns:
        fields.append("e.copyKind")
    rows = db.execute(f"SELECT e.start,e.end,{','.join(fields)} FROM {table} e{joins}")
    for a, b, pid, device, context, stream, corr, node, *extra in rows:
        if not isinstance(a, int) or not isinstance(b, int) or b < a:
            raise ValueError("invalid GPU activity interval")
        if device is not None:
            devices.add(device)
        scope = (pid, device, context)
        symbol = _symbol(*extra) if kind == "KERNEL" else None
        label = kind.lower()
        if kind == "MEMCPY" and extra:
            label = {1: "htod", 2: "dtoh", 8: "dtod"}.get(extra[0], label)
        yield Event(
            a,
            b,
            (*scope, stream) if stream is not None else None,
            (*scope, corr) if corr else None,
            bool(node) if "graphNodeId" in columns else None,
            label,
            symbol,
        )


def _gap(left, right):
    if (
        left is None
        or right is None
        or left.stream is None
        or left.stream != right.stream
        or left.submission is None
        or right.submission is None
    ):
        return "other"
    if left.submission != right.submission:
        return "between_submissions"
    return "within_graph" if left.graph and right.graph else "other"


def _view(events):
    """Classify positive gaps at the two exposed edges of each interval union."""
    gaps = {key: [] for key in ("within_graph", "between_submissions", "other")}
    active = [e for e in events if e.start < e.end]
    if not active:
        raise ValueError("expected a nonempty CUDA graph or kernel interval")
    end = active[0].start
    last = None
    busy = 0
    for i, event in enumerate(active):
        if event.start > end:
            # Tied boundaries have no unique pair of adjacent activities.
            tied = i + 1 < len(active) and active[i + 1].start == event.start
            gaps[_gap(last, None if tied else event)].append(event.start - end)
        if event.end > end:
            busy += event.end - max(end, event.start)
            last = event
            end = event.end
        elif event.end == end:
            last = None
    span = end - active[0].start
    total = sum(e.end - e.start for e in events)
    idle = sum(map(sum, gaps.values()))
    if total < busy or busy + idle != span:
        raise ValueError("inconsistent GPU activity coverage")
    return {
        "calls": len(events),
        "event_ns": total,
        "busy_ns": busy,
        "overlap_ns": total - busy,
        "span_ns": span,
        "idle_ns": idle,
        "gaps": {
            k: {"calls": len(v), "ns": sum(v), "max_ns": max(v, default=None)}
            for k, v in gaps.items()
        },
    }


def _totals(events, key, view):
    totals = defaultdict(lambda: {"calls": 0, "ns": 0})
    for event in events:
        row = totals[key(event)]
        row["calls"] += 1
        row["ns"] += event.end - event.start
    if (
        sum(x["calls"] for x in totals.values()) != view["calls"]
        or sum(x["ns"] for x in totals.values()) != view["event_ns"]
    ):
        raise ValueError("inconsistent event totals")
    return dict(sorted(totals.items(), key=lambda item: (-item[1]["ns"], item[0])))


def summarize(path):
    """Return aggregate activity for a single GPU without process or stream IDs."""
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        devices = set()
        events = sorted(
            (
                e
                for kind in ("KERNEL", "GRAPH_TRACE", "MEMCPY", "MEMSET")
                for e in _events(db, kind, devices)
            ),
            key=lambda e: e.start,
        )
    if len(devices) > 1:
        raise ValueError("expected a single GPU")
    kernels = [e for e in events if e.kind == "kernel"]
    graphs = [e for e in events if e.kind == "graph_trace"]
    if graphs:
        if kernels:
            raise ValueError("mixed graph intervals and kernel activity")
        # A graph envelope includes its internal gaps. GPU busy time is unknown.
        replay = _view(graphs)
        timeline = _view(events)
        return {
            "span_ns": timeline["span_ns"],
            "graphs": {
                "calls": replay["calls"],
                "event_ns": replay["event_ns"],
                "span_ns": replay["span_ns"],
                "between_graphs_ns": replay["idle_ns"],
            },
            "events": _totals(events, lambda e: e.kind, timeline),
        }
    compute = _view(kernels)
    gpu = _view(events)
    if compute["busy_ns"] > gpu["busy_ns"]:
        raise ValueError("kernel coverage exceeds total activity")
    symbols = _totals(kernels, lambda e: e.symbol, compute)
    for name, row in symbols.items():
        row["family"] = _family(name)
    families = _totals(kernels, lambda e: symbols[e.symbol]["family"], compute)
    families.setdefault("unclassified", {"calls": 0, "ns": 0})
    graph = [e for e in kernels if e.graph]
    known = kernels[0].graph is not None
    return {
        "gpu": gpu,
        "kernels": compute,
        "graph_kernel_calls": len(graph) if known else None,
        "graph_submissions": len({e.submission for e in graph})
        if known and all(e.submission is not None for e in graph)
        else None,
        "events": _totals(events, lambda e: e.kind, gpu),
        "families": families,
        "symbols": symbols,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sqlite", type=Path, required=True, help="Nsight SQLite export"
    )
    args = parser.parse_args(argv)
    try:
        report = summarize(args.sqlite)
    except sqlite3.Error:
        parser.error("cannot read the Nsight SQLite export")
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
