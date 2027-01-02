"""Paired single-request latencies, grouped rates and full delivery costs."""

import csv
import math
from bisect import bisect_right
from collections import defaultdict
from statistics import fmean, median

from plan import BATCHES, GROUP, HORIZONS, PAGES, SPECS, require

ROUTES = ("resident", "chronological", "host")


def interval(time):
    return median(time["wall_ns"])


def phase(row, endpoint):
    times = row["times"]
    if endpoint == "chronological" and endpoint not in times:
        return times["resident"]
    return times[endpoint]


def relative(data, h, b, method, endpoint):
    """Pair before reducing observations. CPU and device times never share pairs."""
    pages = []
    order = [[], []]
    groups = []
    for p in PAGES:
        ratios = []
        for cycle in range(4):
            ref = data.device[h, b, p, cycle, "full"]
            r = data.device[h, b, p, cycle, method]
            a, both = phase(r, endpoint), phase(ref, endpoint)
            ratio = interval(a) / interval(both)
            ratios.append(ratio)
            order[int(r["slot"] > ref["slot"])].append(ratio)
            groups.append(a["group_ns"] / both["group_ns"])
        pages.append(median(ratios))
    wins = sum(r <= 0.75 for r in pages)
    before, after = map(median, order)
    primary = h == 2048 and b == 1 and endpoint == "chronological"
    return {
        "h": h,
        "b": b,
        "method": method,
        "route": endpoint,
        **{f"p{p}": pages[p] for p in PAGES},
        "latency_ratio": median(pages),
        "worst_page": max(pages),
        "before": before,
        "after": after,
        "group_ratio": median(groups),
        "pages_at_target": wins,
        "primary_pass": int(wins >= 5 and max(before, after) <= 0.75)
        if primary
        else "-",
    }


def stats(h, b, name, endpoint, wall, group=(), events=()):
    duration = median(wall)
    return {
        "h": h,
        "b": b,
        "method": name,
        "route": endpoint,
        "calls": len(wall),
        "median_us": duration / 1e3,
        "p95_us": sorted(wall)[math.ceil(len(wall) * 0.95) - 1] / 1e3,
        "max_us": max(wall) / 1e3,
        "chains_s": b * 1e9 / duration,
        "decisions_s": b * 2 * (1 if name == "root" else h) * 1e9 / duration,
        "input_rows_s": b * 4 * h * 1e9 / duration,
        "group_us": median(group) / GROUP / 1e3 if group else "-",
        "group_chains_s": b * GROUP * 1e9 / median(group) if group else "-",
        "event_us": median(events) / GROUP / 1e3 if events else "-",
    }


def device(data, h, b, spec):
    name = spec.method
    runs = [data.device[h, b, p, i, name] for p in PAGES for i in range(4)]
    times = []
    for k in ROUTES:
        if k == "chronological" and not spec.stride:
            continue
        phases = [r["times"][k] for r in runs]
        times.append(
            stats(
                h,
                b,
                name,
                k,
                [t for r in phases for t in r["wall_ns"]],
                [r["group_ns"] for r in phases],
                [r["event_ns"] for r in phases],
            )
        )
    memory = [r["memory"] for r in runs]
    launch, grid, threads, shared = spec.shape(h, b)
    attributes = data.end["info"]["functions"][launch]
    meta = {
        "h": h,
        "b": b,
        "method": name,
        "grid": grid,
        "threads": threads,
        "shared_block": shared + attributes["static_shared"],
        "registers": attributes["registers"],
        "local": attributes["local"],
        **{
            k: memory[0][k]
            for k in ("resident_bytes", "full_bytes", "upload_bytes", "download_bytes")
        },
        "max_device_used": max(max(r["allocated"], r["completed"]) for r in memory),
        "max_device_increase": max(
            max(r["allocated"], r["completed"]) - r["before"] for r in memory
        ),
        "setup_us": median(r["setup_ns"] for r in memory) / 1e3,
        "initial_upload_us": median(r["stage_ns"] for r in memory) / 1e3,
        "model_rows": 4 * h * b,
        "paired": h * b * (1 + spec.rounds),
        "prior_maps": h * b if spec.stride else 0,
        "slope_rows": 2 * h * b * spec.rounds if name == "newton" else 0,
        "affine_scans": b * (1 + (spec.rounds if name == "newton" else 0))
        if spec.stride
        else 0,
        "add_scans": b if spec.stride else 0,
        "native_launches": 1,
        "common_launches": 3 if spec.stride else 1,
    }
    return times, meta


def host(data, h, b, method):
    times = []
    setup = []
    for key in ("native", "packed", "fresh"):
        logs = [data.host[h, b, p, method, key]["data"] for p in PAGES]
        observed = [
            int(r["elapsed_ns"]) for x in logs for r in x if r["phase"] == "sample"
        ]
        times.append(stats(h, b, method, key, observed))
        setup.extend(log[0] for log in logs)
    return times, {
        "h": h,
        "b": b,
        "method": method,
        **{
            k + "_us": median(int(x[k + "_ns"]) for x in setup) / 1e3
            for k in ["elapsed", "allocate", "unpack", "prepare", "solve", "pack"]
        },
        "max_extra_plans": max(int(x["rebuilt"]) for x in setup),
        "max_retries": max(int(x["retries"]) for x in setup),
        "max_pairs": max(int(x["pairs"]) for x in setup),
    }


def charges(data, h, b):
    models = [data.models[h, b, p] for p in PAGES]
    return {
        "h": h,
        "b": b,
        **{
            k + "_us": median(int(x["data"][0][k + "_ns"]) for x in models) / 1e3
            for k in ("generate_pack", "validate", "write")
        },
        **{
            k + "_review_us": median(data.audits[h, b, p, k]["wall_ns"] for p in PAGES)
            / 1e3
            if b == 1024
            else "-"
            for k in ("full", "newton", "jacobi")
        },
    }


def telemetry(data, path):
    # A sample reports an earlier interval. Use receipt time only for context.
    xs = [(r["start_ns"], r["end_ns"]) for r in data.device.values()]
    starts = [a for a, _ in xs]
    groups = defaultdict(list)
    with path.open() as f:
        last = 0
        for r in csv.DictReader(f):
            t = int(r["received_ns"])
            require(t >= last, "sample order")
            last = t
            groups["session"].append(r)
            i = bisect_right(starts, t) - 1
            phase = "device_window" if i >= 0 and t <= xs[i][1] else "outside"
            groups[phase].append(r)
    out = []
    for name in ("session", "device_window", "outside"):
        selected = groups[name]
        require(len(selected) > 1, "incomplete telemetry")
        row = {"interval": name, "samples": len(selected)}
        for key in (
            "utilization.gpu",
            "utilization.memory",
            "memory.used",
            "clocks.current.sm",
            "clocks.current.memory",
            "temperature.gpu",
            "power.draw",
        ):
            numbers = [float(x[key]) for x in selected]
            require(all(math.isfinite(v) and v >= 0 for v in numbers), key)
            row[key + "_mean"] = fmean(numbers)
            row[key + "_peak"] = max(numbers)
        out.append(row)
    require(
        len({r["driver_version"] for r in groups["session"]}) == 1, "driver changed"
    )
    return out


def tables(data, path):
    pace, setup, cpu, ratios, preparation = [], [], [], [], []
    for h in HORIZONS:
        for b in BATCHES:
            preparation.append(charges(data, h, b))
            for spec in SPECS:
                times, meta = device(data, h, b, spec)
                pace.extend(times)
                setup.append(meta)
                if spec.stride:
                    ratios.extend(relative(data, h, b, spec.method, k) for k in ROUTES)
            for method in ("serial", "four") if b != 1 else ("serial",):
                times, meta = host(data, h, b, method)
                pace.extend(times)
                cpu.append(meta)
    return {
        "times": pace,
        "device": setup,
        "host": cpu,
        "ratios": ratios,
        "work": preparation,
        "telemetry": telemetry(data, path),
    }
