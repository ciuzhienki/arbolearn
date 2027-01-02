"""Separate service timing, label cost, and board-wide sampling across each process."""

import math
from statistics import mean

import capture
import results
from training.source import FILES, require


def fields(text):
    utilization, memory, power, frequency = (float(v) for v in text.split(","))
    values = (utilization, memory, power, frequency)
    require(
        0 <= utilization <= 100 and all(math.isfinite(x) and x >= 0 for x in values),
        "sensor range",
    )
    return values


def summary(out, frozen, path, boards, backend, requests, labels=None):
    directory = out / path
    meta = capture.read_json(directory / "run.json")
    require(
        meta["backend"] == backend and meta["code"] == 0,
        "failed service or wrong backend",
    )
    require(meta["input"] == capture.sha(boards), "root digest")
    require(meta["binary"] == frozen["worker"], "binary digest")
    require(
        meta["model"] == (None if backend == "fixture" else FILES["final.f32"]),
        "model digest",
    )
    require(
        meta["python"] == frozen["python"]
        and meta["cpu_affinity"] == frozen["cpu_affinity"]
        and len(meta["cpu_affinity"]) == 1,
        "worker environment",
    )
    user, system, kib = (directory / "cpu.txt").read_text().split()
    cpu = float(user) + float(system)
    require(math.isfinite(cpu) and cpu >= 0 and int(kib) > 0, "CPU record")
    ready, replies = capture.observe(directory, boards, requests, labels)
    record = {
        "path": path,
        "backend": backend,
        "requests": len(replies),
        "roots": sum(q.n for q in requests),
        "exact": sum(q.n for q in requests if q.name in {"L", "D"}),
        "transitions": sum(
            r["transitions"]
            for b in replies.values()
            for r in b.get("rows", {}).values()
        ),
        "evaluated": sum(sum(b.get("calls", ())) for b in replies.values())
        + sum(q.n for q in requests if q.name == "X"),
        "calls": sum(len(b.get("calls", ())) for b in replies.values())
        + sum(q.name == "X" for q in requests),
        "terminal": sum(b.get("terminal", 0) for b in replies.values()),
        "wall_s": meta["elapsed_ns"] / 1e9,
        "cpu_s": cpu,
        "ready_ms": ready / 1e6,
        "worker_ms": sum(b.get("ns", 0) for b in replies.values()) / 1e6,
        "model_ms": sum(b.get("model_ns", 0) for b in replies.values()) / 1e6,
        "peak_kib": int(kib),
        "samples": 0,
        "mean_gpu": None,
        "peak_gpu": None,
        "before_mib": None,
        "peak_mib": None,
        "mean_w": None,
        "clock_mhz": None,
    }
    require(
        0 < record["ready_ms"] + record["worker_ms"] <= record["wall_s"] * 1000,
        "inconsistent process and worker time",
    )
    require(
        record["transitions"] + record["roots"]
        == record["terminal"] + record["evaluated"] + record["exact"],
        "charge every model row and every arrival",
    )
    if backend in ("cuda", "winograd"):
        require(meta["board"] == frozen["board"], "changed GPU or driver")
        if path.endswith("/study"):
            require(meta["sensor_code"] in (0, -15), "failed telemetry")
        before = fields(meta["before"])
        rows = [fields(s) for s in (directory / "board.csv").read_text().splitlines()]
        require(
            rows and max(t[1] for t in rows) <= int(meta["board"]["memory.total"]),
            "GPU record",
        )
        util, memory, power, clock = zip(*rows, strict=True)
        record.update(
            samples=len(rows),
            mean_gpu=mean(util),
            peak_gpu=max(util),
            before_mib=before[1],
            peak_mib=max(memory),
            mean_w=mean(power),
            clock_mhz=mean(clock),
        )
    return record, replies


def frontier(stage, table):
    """Descriptive, using actual times within one service, without interpolation."""
    rows = []
    for (name, b, n), sample in table.items():
        if n != 32:
            continue
        scores = sample.outcomes()
        for batch in (32, 1):
            times = table[name, b, batch]

            def cost(other, batch=batch):
                t = sorted(other.times())
                if batch == 32:
                    return sum(t)
                return t[(len(t) - 1) // 2] + t[len(t) // 2]

            choices = [v for v in table.values() if v.size == batch]
            feasible = [v for v in choices if cost(v) <= cost(times)]
            better = [
                v for v in choices if sum(table[*v.cell, 32].outcomes()) <= sum(scores)
            ]

            def loss(other, table=table):
                return sum(table[*other.cell, 32].outcomes())

            at_time = min(
                feasible, key=lambda v, loss=loss, cost=cost: (loss(v), cost(v))
            )
            at_quality = min(
                better, key=lambda v, loss=loss, cost=cost: (cost(v), loss(v))
            )
            observed = times.outcomes()
            subset = min(
                (v for v in choices if sum(v.outcomes()) <= sum(observed)),
                key=lambda v, cost=cost: (cost(v), sum(v.outcomes())),
            )
            rows.append(
                {
                    "stage": stage,
                    "method": name,
                    "budget": b,
                    "batch": batch,
                    "at_time": f"{at_time.name}/{at_time.budget}",
                    "regret_avoidable": (sum(scores) - loss(at_time)) / len(scores),
                    "at_quality": f"{at_quality.name}/{at_quality.budget}",
                    "relative_cost": cost(at_quality) / cost(times),
                    "quality_roots": len(scores),
                    "timed_roots": len(observed),
                    "paired_cost": results.time_ratio(at_quality, times),
                    "timed_set_at_quality": f"{subset.name}/{subset.budget}",
                    "timed_set_cost": cost(subset) / cost(times),
                }
            )
    return rows
