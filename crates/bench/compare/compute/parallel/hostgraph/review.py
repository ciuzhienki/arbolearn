"""Rebuild score, timing and cost checks on a CPU from two measured groups."""

import argparse
import json
import math
import struct
from pathlib import Path

import design as d
import results
import runtime


def natural(value):
    return type(value) is int and value > 0


def unique(pairs):
    data = dict(pairs)
    d.check(len(pairs) == len(data), "duplicate JSON field")
    return data


def validate(raw, job, reference):
    _, mode, n, calls = job
    d.check(
        set(raw)
        == {
            "math",
            "rows",
            "panel_rows",
            "plan",
            "setup_ns",
            "routes",
            "orders",
            "trials",
            "scores",
        },
        "worker fields",
    )
    d.check(
        raw["math"] == mode
        and type(raw["rows"]) is int
        and raw["rows"] == n
        and raw["panel_rows"] == d.PANEL,
        "wrong job",
    )
    d.check(
        raw["routes"] == d.ROUTES
        and d.canonical(raw["orders"]) == d.canonical(d.ORDERS),
        "route labels",
    )
    stem, block, scratch = raw["plan"]
    d.check(
        all(type(v) is int and v >= 0 for v in (stem, block)) and natural(scratch),
        "plan",
    )
    setup = raw["setup_ns"]
    d.check(
        set(setup) == {"load", "direct", "reserve", "eager", "capture", "graph"}
        and all(map(natural, setup.values())),
        "setup times",
    )
    d.check(
        [row[:2] for row in raw["trials"]] == calls, "wrong scheduled window or order"
    )
    for start, order, ns in raw["trials"]:
        d.check(
            type(start) is type(order) is int
            and len(ns) == 3
            and all(map(natural, ns)),
            "trial",
        )
    d.check(
        set(raw["scores"]) == {str(start) for start, _ in calls},
        "missing score vectors",
    )
    for bits in raw["scores"].values():
        d.check(len(bits) == 66 * n, "output shape")
        for j, word in enumerate(bits):
            d.check(type(word) is int and 0 <= word < 1 << 32, "binary32 word")
            (value,) = struct.unpack("<f", struct.pack("<I", word))
            d.check(
                math.isfinite(value) and (j % 66 != 65 or abs(value) <= 1),
                "output range",
            )
    left = [x for row in reference[: min(n, 2)] for x in row]
    right = raw["scores"]["0"][: len(left)]
    d.check(len(left) == 66 * min(n, 2), "reference length")
    error = max(
        abs(a - struct.unpack("<f", struct.pack("<I", b))[0])
        for a, b in zip(left, right, strict=True)
    )
    d.check(error < d.forward.LIMIT, "forward reference error")
    return error


def resources(status, claim):
    d.check(
        status["complete"] is True
        and natural(status["features_ns"])
        and natural(status["write_ns"]),
        "incomplete collection",
    )
    d.check(natural(claim["utc_ns"]), "registration UTC")
    stop = claim["start"]
    d.check(natural(stop) and len(status["runs"]) == len(d.schedule()), "worker count")
    for info in status["runs"]:
        d.check(info["exit"] == 0 and info["passed"] is True, "worker failed")
        d.check(stop <= info["start"] < info["stop"], "process order")
        stop = info["stop"]
        for field in ("wall_ns", "cpu_ns", "rss_kib"):
            d.check(natural(info[field]), "process resources")
        d.check(info["stop"] - info["start"] == info["wall_ns"], "process duration")
    d.check(
        status["monitor"]["state"] in ("stopped", "exited", "unavailable"),
        "unknown monitor status",
    )
    runtime.exclusive(status["after"])
    telemetry = []
    last = claim["start"]
    for t, fields in status["samples"]:
        d.check(natural(t) and t >= last, "sample time")
        last = t
        try:
            util, used, power, clock = map(float, fields.split(","))
        except ValueError:
            continue
        if (
            0 <= util <= 100
            and 0 <= used <= int(claim["board"]["memory.total"])
            and all(math.isfinite(x) and x >= 0 for x in (power, clock))
        ):
            telemetry.append((t, used))
    return telemetry


def rebuild(folder, inputs, fresh):
    source, worker = d.identity()
    d.features(inputs)
    reference = d.forward.reference(inputs)
    claim = d.load(folder / "claim.json")
    d.check(
        claim["source"] == source
        and claim["plan"] == d.digest(d.canonical(d.plan()))
        and claim["features"] == worker["features_sha256"],
        "wrong registration",
    )
    d.check(
        claim["cpu"][1:] != claim["sampler"][1:]
        and claim["cpu"][0] != claim["sampler"][0],
        "sampler placement",
    )
    runtime.verify(claim, worker, fresh, folder)
    if not fresh:
        d.check(
            d.inventory(folder) == (d.HERE / "records.sha256").read_bytes(),
            "changed records",
        )
    d.check(
        {p.name for p in folder.iterdir()}
        == {"claim.json", "status.json", "jobs.json"}
        | ({"build.json"} if fresh else set())
        | {f"{i:02}.json" for i in range(len(d.schedule()))},
        "wrong file set",
    )
    d.check(
        d.canonical(d.load(folder / "jobs.json")) == d.canonical(d.jobs()),
        "job descriptions",
    )
    status = d.load(folder / "status.json")
    samples = resources(status, claim)
    raws, errors, signatures = [], [], {}
    for i, job in enumerate(d.plan()):
        raw = json.loads(
            (folder / f"{i:02}.json").read_bytes(), object_pairs_hook=unique
        )
        errors.append(validate(raw, job, reference))
        signature = d.digest(d.canonical([raw["plan"], raw["scores"]]))
        key = tuple(job[1:3])
        d.check(
            signatures.setdefault(key, signature) == signature,
            "plan or scores changed across restarts",
        )
        raws.append(raw)
    return results.tables(raws, status, samples, errors)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", required=True, type=Path)
    cli.add_argument("--input", required=True, type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--fresh", action="store_true")
    args = cli.parse_args()
    d.check(not args.fresh or args.out, "fresh review requires --out")
    tables = rebuild(args.records, args.input, args.fresh)
    if args.out:
        args.out.mkdir(parents=True)
    for name, content in tables.items():
        if args.out:
            d.write(args.out / name, content)
        else:
            d.check((d.HERE / name).read_bytes() == content, f"stale {name}")
    print("Checked all 24 host graph workers and 864 matched prediction triplets")
