"""Split CUDA node-trace dispatch and gaps. Run beside the existing control driver."""

import hashlib
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path("bench/compare/training").resolve()))
from control_profile_checks import _live_counts, _root_updates, passes, trace_header
from control_profile_trace import kernel_events


def category(name):
    if name.startswith(("ampere_sgemm_", "gemmSN_NN")):
        return "gemm"
    for symbol in ("first", "refresh", "step", "guard"):
        if name.startswith(symbol + "_kernel_"):
            return symbol
    if name.startswith("guard_"):
        return "guard"
    return "other"


def extract(db):
    # Use the existing kernel name resolver. Join on times, and reject
    # ambiguous keys instead of guessing how the profiler sorted them.
    node = {}
    for a, b, sid, graph in db.execute(
        "SELECT start,end,streamId,graphNodeId FROM CUPTI_ACTIVITY_KIND_KERNEL"
    ):
        key = a, b, sid
        if key in node:
            raise ValueError("ambiguous kernel time and stream")
        node[key] = bool(graph)
    streams = set()
    count, nanos = Counter(), Counter()
    gaps, gap_count = Counter(), Counter()
    prior = None
    for a, b, sid, name in kernel_events(db, stream=True):
        where = "graph" if node.pop((a, b, sid)) else "outside"
        key = where + "_" + category(name)
        count[key] += 1
        nanos[key] += b - a
        if prior is not None and a >= prior[0]:
            edge = prior[1] + "_to_" + where
            gaps[edge] += a - prior[0]
            gap_count[edge] += 1
        prior = b, where
        streams.add(sid)
    if node:
        raise ValueError("incomplete kernel events")
    return {
        "count": count,
        "ns": nanos,
        "consecutive_ns": gaps,
        "consecutive": gap_count,
        "kernel_streams": len(streams),
    }


def main(prefix, report):
    header = trace_header(Path(prefix + ".log"))
    data, build = header["problem"], header["build"]
    spec = data["spec"]
    if spec != report["spec"] or build != report["build"]:
        raise ValueError("header mismatch")
    identity = json.dumps(
        [header["weights"], data["samples"], data["features"], data["legal"]],
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    live = _live_counts(data)
    roots = _root_updates(data, build)
    n = report["repeat"]
    forwards, backwards = passes(data, "train", build)
    uri = Path(prefix + ".sqlite").resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        detail = extract(db)
    c = detail["count"]
    if (
        sum(c.values()) != report["kernels"]["calls"]
        or sum(v for k, v in c.items() if k.startswith("graph_"))
        != report["graph_nodes"]["kernel"]["calls"]
        or c["graph_first"] != n * len(roots)
        or c["outside_first"] != n * (sum(bool(k) for k in live) - len(roots))
        or c["outside_refresh"] != n * (spec["steps"] + len(roots))
        or c["outside_step"] != 4 * n * spec["steps"]
        or c["graph_guard"] != n * spec["steps"]
    ):
        raise ValueError("mismatched node counts")
    expected = n * (2 * forwards + 3 * backwards)
    gemm = c["graph_gemm"] + c["outside_gemm"]
    if gemm != expected:
        raise ValueError("inspect hardware-specific matrix kernel names")
    detail.update(
        input_digest=hashlib.sha256(identity).hexdigest(),
        live=live,
        root_steps=sorted(roots),
        main_products=expected,
        matched_products=gemm,
        padded_rows=sum(spec["batch"] - live[i] for i in roots),
    )
    print(json.dumps(detail, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1], json.loads(Path(sys.argv[2]).read_bytes()))
