"""Audit per-fit GPU activity in the A16 graph layout panel."""

import argparse
import csv
import io
import json
import re
from pathlib import Path

ARCHIVE = (
    Path(__file__).resolve().parents[7]
    / "docs/performance/burn/profiling/a16-live-groups/layouts/profile"
)
TASKS = ("lake", "inventory", "cliff")
ARMS = ("stock", "current", "prefix")
NT = "ampere_sgemm_128x32_nt"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def expect(row, **fields):
    for k, v in fields.items():
        check(row[k] == v and type(row[k]) is type(v), f"unexpected {k}")


def ns(ms):
    # The exporter starts with integer nanosecond totals.
    check(type(ms) in (float, int) and 0 <= ms < float("inf"), "invalid duration")
    value = round(ms * 1e6)
    check(value / 1e6 == ms, "fractional nanoseconds")
    return value


def duration(item, calls):
    expect(item, calls=calls)
    return ns(item["total_ms"])


def totals(events):
    return (
        sum(item["calls"] for item in events.values()),
        sum(ns(item["total_ms"]) for item in events.values()),
    )


def hashes(r, *names):
    keys = [k + "_sha256" for k in names]
    check(all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in keys), "invalid SHA-256")
    return {k: r[k] for k in keys}


def node(d):
    expect(
        d,
        scope="warm",
        operation="train",
        backend="rust",
        workers=2,
        warmup=8,
        repeat=6,
    )
    n, steps = d["repeat"], d["spec"]["steps"]
    kernels, nodes = d["kernel_breakdown"], d["graph_nodes"]
    for k in kernels.values():
        check(type(k["calls"]) is int and k["calls"] > 0, "kernel count")
    count, total = totals(kernels)
    check(total == duration(d["kernels"], count), "kernel sum")
    for prefix, expected in d["checked_kernels"].items():
        calls = sum(v["calls"] for k, v in kernels.items() if k.startswith(prefix))
        check(calls == expected == n * steps, f"dispatch {prefix}")
    nt_count = kernels[NT]["calls"] if NT in kernels else 0
    check(nt_count in (0, n * steps), "partial NT coverage")
    nt = ns(kernels[NT]["total_ms"]) if NT in kernels else 0

    copies = d["transfers"]
    check(set(copies) == {"dtoh", "memset"}, "unexpected transfers")
    dtoh, fill = copies["dtoh"], copies["memset"]
    check(dtoh["ns"] >= 0 and fill["ns"] >= 0, "transfer duration")
    expect(dtoh, calls=n, bytes=n * steps * 4)
    expect(d["payload"]["required_bytes"], htod=0, dtoh=dtoh["bytes"])
    expect(d["payload"]["extra_bytes"], htod=0, dtoh=0)
    for name, calls in [("kernel", count), ("memset", fill["calls"])]:
        expect(nodes[name], calls=calls)
        check(calls == n * nodes[name]["distinct_ids"], "graph node count")
    active = ns(d["gpu_busy_ms"])
    # These serial captures have no overlapping GPU intervals.
    check(active == total + dtoh["ns"] + fill["ns"], "GPU union")
    check(active + ns(d["gpu_idle"]["total_ms"]) == ns(d["gpu_span_ms"]), "GPU span")

    api, groups, waits = d["api"], d["api_groups"], d["synchronization"]
    check(totals(api) == totals(groups), "API totals")
    launch = duration(api["cuGraphLaunch"], n)
    copy = duration(api["cuMemcpyDtoHAsync_v2"], n)
    check(launch == duration(groups["launch"], n), "graph launches")
    check(copy == duration(groups["copy"], n), "copy API")
    check(duration(groups["allocate"], 0) == 0, "allocation API")
    check(set(waits) == {"event", "context"}, "unexpected synchronization")
    event = duration(api["cuEventSynchronize"], n)
    context = duration(api["cuCtxSynchronize"], 1)
    check(event + context == duration(groups["synchronize"], n + 1), "sync API")
    for m in d["driver_memory"].values():
        initial, allocated = m["initial_bytes"], m["allocated_bytes"]
        check(min(initial, allocated, m["freed_bytes"]) >= 0, "negative memory count")
        final = initial + allocated - m["freed_bytes"]
        expect(m, complete=True, final_bytes=final)
        check(
            0 <= final <= m["peak_bytes"] <= initial + allocated
            and m["peak_bytes"] >= initial,
            "peak bytes",
        )
    device = d["driver_memory"]["device"]

    def us(value):
        return f"{value / (1000 * n):.3f}"

    return {
        "kernels": count // n,
        "nt_calls": nt_count // n,
        "kernel_us": us(total),
        "nt_us": us(nt),
        "other_us": us(total - nt),
        "active_us": us(active),
        "memset_us": us(fill["ns"]),
        "dtoh_us": us(dtoh["ns"]),
        "event_wait_us": us(duration(waits["event"], n)),
        "event_api_us": us(event),
        "launch_api_us": us(launch),
        "copy_api_us": us(copy),
        "dtoh_bytes": dtoh["bytes"] // n,
        "allocation_api_calls": groups["allocate"]["calls"] // n,
        "range_context_wait_ns": duration(waits["context"], 1),
        "range_device_initial_bytes": device["initial_bytes"],
        "range_device_allocated_bytes": device["allocated_bytes"],
    }


def check_jit(d, current):
    hashes(d, "program", "workload", "replay", "jax_worker")
    expect(d, program_sha256=current, backend="jax", device="gpu", workers=2)
    expect(d, warmup=5, repeat=12, jax_unroll=4, jax_powi=True, jax_controls=True)
    expect(d, jax_compact=False, jax_static=False)
    spec = d["spec"]
    expect(spec, engine="rolling", task="cliff", seed=3283, steps=24, group_steps=6)
    expect(spec, method="double", sync=5, batch=65, hidden=127, defer_losses=True)
    expect(spec, boundary="fit", inference="graph", gamma=0.95, rate=0.004)
    rows = d["jax_successor_rows"]
    live = rows["live_by_step"]
    check(len(live) == spec["steps"] and all(0 <= k <= 65 for k in live), "live rows")
    expect(
        rows,
        input_by_step=[65] * 24,
        input_per_fit=1560,
        live_per_fit=sum(live),
        padding_per_fit=1560 - sum(live),
    )
    events = d["compiler_events"]
    expect(events, setup=1, infer=1, first_fit=2, warmup=0, repeat=0, shutdown=0)


def check_whole(data):
    """Cross-check relative timestamps from the two independent Lake exports."""
    check(set(data) == {"stock", "current"}, "whole-graph pair")
    for row in data.values():
        graphs, launches, copies = row["graphs"], row["launches"], row["copies"]
        summary = row["summary"]
        excluded = [g for g in graphs if g[1] < 0]
        kept = [g for g in graphs if g[0] >= 0]
        check(len(excluded) == 8 and len(kept) == 6, "capture counts")
        check(len(graphs) == len({g[2] for g in graphs}) == 14, "graph IDs")
        expect(
            summary["excluded"],
            reason="before_capture",
            matched_by="correlationId",
            first_start_ns=excluded[0][0],
            last_end_ns=excluded[-1][1],
        )
        groups = {
            "before": graphs,
            "kept": kept,
            "excluded": excluded,
            "launch": launches,
        }
        for name, events in groups.items():
            total = duration(summary[name], len(events))
            check(all(a < b for a, b, _ in events), "invalid interval")
            check(total == sum(b - a for a, b, _ in events), name)
        for graph, launch, copy in zip(kept, launches, copies, strict=True):
            a, b, cid = graph
            u, v, kind, size = copy
            check(
                cid == launch[2] and 0 <= launch[0] <= a <= b <= u <= v, "correlation"
            )
            check((kind, size) == (2, 64), "whole graph copy")
        transferred = sum(v - u for u, v, _, _ in copies)
        expect(summary["dtoh"], calls=6, bytes=384, ns=transferred)
        span = copies[-1][1] - kept[0][0]
        check(span == ns(summary["gpu_span_ms"]), "whole-graph span")


def load(folder):
    return {
        (t, a): json.loads((folder / f"{t}-{a}.json").read_text())
        for t in TASKS
        for a in ARMS
    }


def render(reports, jit):
    ref = reports["lake", "stock"]
    spec = ref["spec"]
    expect(spec, engine="graph", method="double", boundary="fit", inference="graph")
    expect(
        spec, batch=256, hidden=192, steps=16, sync=5, seed=5573, gamma=0.95, rate=0.004
    )
    programs = {a: reports["lake", a]["program_sha256"] for a in ARMS}
    check(len(set(programs.values())) == len(ARMS), "expected distinct programs")
    for key in ("workload_sha256", "replay_sha256"):
        check(len({reports[t, "stock"][key] for t in TASKS}) == len(TASKS), key)
    check_jit(jit, programs["current"])
    rows = []
    for task in TASKS:
        ids = hashes(reports[task, "stock"], "workload", "replay")
        for arm in ARMS:
            d = reports[task, arm]
            expect(d, program_sha256=programs[arm], spec=spec | {"task": task}, **ids)
            expect(
                d,
                build=jit["build"],
                accelerator=ref["accelerator"],
                profiler=ref["profiler"],
            )
            keys = hashes(d, "program", "workload", "replay")
            try:
                timings = node(d)
            except (KeyError, ValueError) as error:
                raise ValueError(f"{task}-{arm} failed on {error}") from error
            rows.append({"task": task, "layout": arm, **timings, **keys})
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, help="new node reports and jit.json")
    folder = parser.parse_args().reports or ARCHIVE
    summary = render(load(folder), json.loads((folder / "jit.json").read_text()))
    if folder == ARCHIVE:
        check_whole(json.loads((folder / "whole.json").read_text()))
        check(summary == (folder / "fits.csv").read_text(), "archived CSV changed")
    print(summary, end="")


if __name__ == "__main__":
    main()
