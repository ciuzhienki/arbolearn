"""Rebuild session accounting, score checks and summaries without CUDA."""

import argparse
import itertools
import json
import math
import struct
from pathlib import Path

import comparison
import plan as p
import runtime
from plan import d
from review import natural, unique


def counts(case, route):
    requests = len(case["requests"])
    shapes = len({len(ids) for ids in case["requests"]})
    if route == 0:
        return [0, 0, 0]
    if route == 1:
        return [shapes, 0, 0]
    if route == 2:
        return [shapes, shapes, requests - shapes]
    d.check(case["name"] == p.ALT and route == 3, "single-slot schedule")
    return [requests, 0, 0]


def service(raw, job):
    billed = 0
    for case, spec in zip(raw["cases"], job["cases"], strict=True):
        d.check(
            set(case) == {"name", "runs"} and case["name"] == spec["name"],
            "mismatched case",
        )
        for run, route in zip(case["runs"], spec["order"], strict=True):
            values = [run[k] for k in ("allocations", "captures", "replays")]
            d.check(
                set(run)
                == {"route", "ends", "wall", "allocations", "captures", "replays"}
                and type(run["route"]) is int
                and run["route"] == route
                and d.canonical(values) == d.canonical(counts(spec, route)),
                "wrong route or graph usage",
            )
            d.check(
                len(run["ends"]) == len(spec["requests"])
                and natural(run["wall"])
                and all(map(natural, run["ends"]))
                and min(comparison.latencies(run)) > 0
                and run["ends"][-1] < run["wall"],
                "invalid session clock",
            )
            billed += run["wall"]
    return billed


def scores(raw, job, reference, observed):
    expected = {"1": {"0"}, "32": set(map(str, range(32)))}
    for case in job["cases"]:
        for ids in case["requests"]:
            expected[str(len(ids))].update(map(str, ids))
    received = raw["scores"]
    d.check(received.keys() == expected.keys(), "wrong score shapes")
    error = 0.0
    for shape, keys in expected.items():
        d.check(received[shape].keys() == keys, "wrong score panel")
        for label, bits in received[shape].items():
            key = (raw["math"], shape, label)
            d.check(
                len(bits) == 66
                and all(type(x) is int and 0 <= x < 2**32 for x in bits),
                "invalid score words",
            )
            values = struct.unpack("<66f", struct.pack("<66I", *bits))
            d.check(
                all(map(math.isfinite, values)) and abs(values[-1]) <= 1, "score range"
            )
            d.check(
                observed.setdefault(key, bits) == bits, "changed score across processes"
            )
            if int(label) < 2:
                error = max(
                    error,
                    max(
                        abs(a - b)
                        for a, b in zip(values, reference[int(label)], strict=True)
                    ),
                )
    d.check(error < d.forward.LIMIT, "reference error")
    return error


def validate(raw, job, reference, observed):
    d.check(
        set(raw) == {"math", "restart", "load", "direct", "plans", "cases", "scores"}
        and raw["math"] == job["math"]
        and type(raw["restart"]) is int
        and raw["restart"] == job["restart"],
        "wrong worker",
    )
    for plan, n in zip(raw["plans"], (1, 32), strict=True):
        grids = 4 * (
            n * (128 + 2 * 4096 + 66) + (64 if raw["math"] == "winograd" else 0)
        )
        d.check(
            len(plan) == 5
            and all(type(v) is int and v >= 0 for v in plan)
            and plan[0] == n
            and plan[3] > 0
            and plan[4] == grids,
            "invalid allocation",
        )
    d.check(
        observed.setdefault(raw["math"], raw["plans"]) == raw["plans"],
        "changed direct plan",
    )
    d.check(
        natural(raw["load"])
        and len(raw["direct"]) == 2
        and all(map(natural, raw["direct"])),
        "invalid cold clocks",
    )
    return service(raw, job), scores(raw, job, reference, observed)


def telemetry(status, claim):
    d.check(
        status["complete"] is True
        and "failure" not in status
        and all(natural(status[k]) for k in ("features_ns", "stage_ns", "stop"))
        and all(natural(claim[k]) for k in ("utc_ns", "start")),
        "incomplete collection",
    )
    runtime.exclusive(status["after"])
    d.check(
        status["monitor"]["state"] in ("stopped", "exited", "unavailable"),
        "unknown monitor status",
    )
    rows = []
    last = claim["start"]
    for t, s in status["samples"]:
        d.check(natural(t) and last <= t <= status["stop"], "sensor clock")
        last = t
        try:
            util, mib, power, clock = map(float, s.split(","))
        except ValueError:
            continue
        if (
            0 <= util <= 100
            and 0 <= mib <= int(claim["board"]["memory.total"])
            and all(math.isfinite(v) and v >= 0 for v in (power, clock))
        ):
            rows.append((t, util, mib, power, clock))
    return rows


def rebuild(folder, inputs, fresh):
    identity = p.identity()
    jobs = p.jobs()
    d.features(inputs)
    reference = d.forward.reference(inputs)
    d.check(
        {f.name for f in folder.iterdir()}
        == {"claim.json", "build.json", "jobs.json", "status.json"}
        | {f"{i:02}.json" for i in range(len(jobs))},
        "wrong file set",
    )
    claim = d.load(folder / "claim.json")
    p.verify(d.load(folder / "build.json"), claim, fresh)
    d.check(
        all(claim[k] == v for k, v in identity.items())
        and d.canonical(d.load(folder / "jobs.json")) == d.canonical(jobs),
        "registration mismatch",
    )
    if not fresh:
        d.check(
            d.inventory(folder) == (p.HERE / "records.sha256").read_bytes(),
            "changed archive",
        )
    status = d.load(folder / "status.json")
    rows = telemetry(status, claim)
    seen, raws, resources = {}, [], []
    last = claim["start"]
    for i, (stats, job) in enumerate(zip(status["runs"], jobs, strict=True)):
        start, end = stats["start"], stats["stop"]
        d.check(
            stats["exit"] == 0
            and all(map(natural, (start, end, stats["cpu_ns"], stats["rss_kib"])))
            and last <= start < end <= status["stop"],
            "worker clocks",
        )
        runtime.exclusive(stats["after"])
        last = end
        raw = json.loads(
            (folder / f"{i:02}.json").read_bytes(), object_pairs_hook=unique
        )
        service_ns, error = validate(raw, job, reference, seen)
        raws.append(raw)
        residual = end - start - service_ns - raw["load"] - sum(raw["direct"])
        d.check(residual >= 0, "service exceeds worker duration")
        samples = [row for row in rows if start <= row[0] <= end]
        peak = {
            k: max((r[n] for r in samples), default=None)
            for n, k in enumerate(("util_pct", "mib", "watts", "mhz"), 1)
        }
        resources.append(
            {
                "process": i,
                "case": job["cases"][0]["name"],
                "math": raw["math"],
                "restart": raw["restart"],
                "load_ns": raw["load"],
                "first_1_ns": raw["direct"][0],
                "first_32_ns": raw["direct"][1],
                "sessions_ns": service_ns,
                "other_ns": residual,
                "wall_ns": end - start,
                "cpu_ns": stats["cpu_ns"],
                "rss_kib": stats["rss_kib"],
                "direct_device_bytes": max(a[3] for a in raw["plans"])
                + max(a[4] for a in raw["plans"]),
                "reference_max_abs": error,
                "samples": len(samples),
                **peak,
            }
        )
    monitor = {
        "state": status["monitor"]["state"],
        "features_ns": status["features_ns"],
        "stage_ns": status["stage_ns"],
        "readings": len(status["samples"]),
        "valid": len(rows),
        "malformed": len(status["samples"]) - len(rows),
        "unsampled": sum(r["samples"] == 0 for r in resources),
        "max_gap_ns": max(
            (b[0] - a[0] for a, b in itertools.pairwise(rows)), default=None
        ),
    }
    return comparison.tables(raws, resources, monitor)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--fresh", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    d.check(not args.fresh or args.out, "fresh review requires --out")
    tables = rebuild(args.records, args.input, args.fresh)
    if args.out:
        args.out.mkdir(parents=True)
    for name, content in tables.items():
        if args.out:
            d.write(args.out / name, content)
        else:
            d.check((p.HERE / name).read_bytes() == content, f"stale {name}")
    print("Verified 64 workers, 208 complete sessions and 19,712 consecutive requests")
