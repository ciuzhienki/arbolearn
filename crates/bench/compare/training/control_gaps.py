"""Tabulate CUDA training profiles of one workload. Times cover the whole range.

Pass node, whole-graph, compiler or allocator JSON files from control_profile.py.
"""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

from control_config import boundary_label, workload_spec
from control_groups import deferred_losses
from control_profile_checks import product_matcher


def activity(report, matches):
    """GPU and host unions can overlap. Their complements also differ."""
    span, busy = report["gpu_span_ms"], report["gpu_busy_ms"]
    idle = report["gpu_idle"]["total_ms"]
    if not (
        0 <= busy <= span
        and 0 <= idle <= span
        and math.isfinite(span)
        and math.isclose(span, busy + idle, abs_tol=1e-9)
    ):
        raise ValueError("inconsistent GPU activity")
    calls = report["kernels"]["calls"]
    symbols = report["kernel_breakdown"]
    if sum(v["calls"] for v in symbols.values()) != calls:
        raise ValueError("incomplete kernel breakdown")
    graph = (report["graph_nodes"] or {}).get("kernel", {}).get("calls")
    if graph is not None and not 0 <= graph <= calls:
        raise ValueError("inconsistent graph kernel count")
    return {
        "busy_ms": busy,
        "idle_ms": idle,
        "max_idle_us": report["gpu_idle"]["max_us"],
        "kernels": calls,
        "graph_kernels": graph,
        "gemm": sum(v["calls"] for k, v in symbols.items() if matches(k)),
        "refresh_kernels": sum(
            v["calls"] for k, v in symbols.items() if k.startswith("refresh_kernel_")
        ),
    }


def envelopes(report):
    """An interval includes gaps between kernels. Keep it distinct from busy time."""
    if any(
        k in report
        for k in (
            "kernels",
            "gpu_busy_ms",
            "gpu_idle",
            "graph_nodes",
            "kernel_breakdown",
        )
    ):
        raise ValueError("mixed node and graph traces")
    graphs = report["graphs"]
    extra = report.get("external", {"calls": 0, "total_ms": 0})
    span = report["gpu_span_ms"]
    for row, minimum in ((graphs, 1), (extra, 0)):
        if (
            type(row["calls"]) is not int
            or row["calls"] < minimum
            or not math.isfinite(span)
            or not 0 <= row["total_ms"] <= span
            or (not row["calls"] and row["total_ms"])
        ):
            raise ValueError("inconsistent GPU graph interval")
    return {
        "graph_intervals": graphs["calls"],
        "graph_interval_ms": graphs["total_ms"],
        "refresh_kernels": extra["calls"],
        "refresh_ms": extra["total_ms"],
    }


def api_summary(report, samples):
    clocks = [s["sm_mhz"] for s in samples or []]
    memory = (report["driver_memory"] or {}).get("device", {})
    copies = report["transfers"]
    groups = report["api_groups"]
    return {
        "sm_reads": len(clocks),
        "sm_min": min(clocks, default=None),
        "sm_max": max(clocks, default=None),
        "span_ms": report["gpu_span_ms"],
        "api_ms": report["host_api_busy_ms"],
        "api_gaps_ms": report["host_api_gaps"]["total_ms"],
        "api_gaps_over_500us_ms": report["host_gaps_over_500us"]["total_ms"],
        "launch_calls": groups["launch"]["calls"],
        "graph_launches": report["api"].get("cuGraphLaunch", {}).get("calls", 0),
        "synchronize_calls": groups["synchronize"]["calls"],
        "allocation_calls": groups["allocate"]["calls"],
        "event_queries": report["api"].get("cuEventQuery", {}).get("calls", 0),
        "event_sync": report["api"].get("cuEventSynchronize", {}).get("calls", 0),
        "htod_bytes": copies.get("htod", {}).get("bytes", 0),
        "dtod_bytes": copies.get("dtod", {}).get("bytes", 0),
        "dtoh_bytes": copies["dtoh"]["bytes"],
        "dtoh_calls": copies["dtoh"]["calls"],
        "dtoh_ns": copies["dtoh"]["ns"],
        "module_calls": groups["module"]["calls"],
        "allocated_bytes": memory["allocated_bytes"]
        if memory.get("complete")
        else None,
    }


def observations(report, matches):
    if report.get("device", "gpu") != "gpu":
        raise ValueError("expected CUDA measurements")
    if "compiler_events" in report:
        events = report["compiler_events"]
        stages = ("setup", "infer", "first_fit", "warmup", "repeat", "shutdown")
        yield {"scope": "compiler", **{"compile_" + k: events[k] for k in stages}}
    elif report["operation"] != "train":
        raise ValueError("expected training measurements")
    elif report.get("samples"):
        for sample in report["samples"]:
            pool = sample["allocator"]
            yield {
                "scope": "allocator",
                "after_calls": sample["calls"],
                "live_bytes": pool["live_bytes"],
                "reserved_bytes": pool["reserved_bytes"],
            }
    elif report.get("scope") in ("warm", "first") and (
        "graphs" in report or "kernels" in report
    ):
        if "graphs" in report:
            device = envelopes(report)
            kind = "graph"
        else:
            device = activity(report, matches)
            kind = "kernel"
        yield {
            "scope": report["scope"],
            "trace": kind,
            **api_summary(report, report[kind + "_clocks"]),
            **device,
        }
    else:
        raise ValueError(
            "expected a node trace, graph trace, compiler log or allocator samples"
        )


def identity(report, compare_programs):
    deferred_losses(
        report["spec"],
        backend=report.get("device", "gpu"),
        transfer=report.get("model_transfer", False),
        static=report.get("jax_static", False),
    )
    shared = ("workload_sha256", "workers", "affinity", "build")
    if not compare_programs:
        keys = ("program_sha256", *shared)
        return workload_spec(report["spec"]), [report[k] for k in keys]

    # A controlled executable swap must keep the recorded replay, the
    # observation boundary and the sampling schedule fixed.
    keys = (
        *shared,
        "replay_sha256",
        "machine",
        "backend",
        "operation",
        "warmup",
        "repeat",
        "scope",
    )
    for key in ("program_sha256", "workload_sha256", "replay_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", report[key]):
            raise ValueError(f"invalid {key}")
    if report["backend"] != "rust" or report["scope"] not in ("warm", "first"):
        raise ValueError("expected Rust CUDA traces")
    return report["spec"], [report[k] for k in keys], "graphs" in report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--gemm-symbol",
        type=product_matcher,
        required=True,
        help="comma-separated fragments",
    )
    cli.add_argument(
        "--compare-programs",
        action="store_true",
        help="compare Rust binaries with identical build flags, replay and tracing conditions",
    )
    cli.add_argument("reports", nargs="+", type=Path)
    args = cli.parse_args(argv)
    if len({p.stem for p in args.reports}) != len(args.reports):
        cli.error("duplicate profile name")
    rows = []
    expected = None
    for path in args.reports:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            if type(report["repeat"]) is not int or report["repeat"] < 1:
                raise ValueError("expected a positive request count")
            spec = report["spec"]
            current = identity(report, args.compare_programs)
            if expected is not None and current != expected:
                raise ValueError("different workload, program or worker configuration")
            expected = current
            label = {
                "case": path.stem,
                "engine": "jax" if report["backend"] == "jax" else spec["engine"],
                "boundary": boundary_label(spec),
                "warmup": report["warmup"],
                "repeat": report["repeat"],
            }
            if args.compare_programs:
                label["program_sha256"] = report["program_sha256"]
                label["replay_sha256"] = report["replay_sha256"]
            rows.extend(label | row for row in observations(report, args.gemm_symbol))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            cli.error(f"{path.name}: {error}")
    # A failed final input must never leave a partial CSV on stdout.
    fields = dict.fromkeys(k for row in rows for k in row)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(fields), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
