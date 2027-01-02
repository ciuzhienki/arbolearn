"""Recompute the comparison from paid packets, archived outputs, and timings."""
# usage: audit.py --records DIR [--validation FILE] [--output NEW_DIR]

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from statistics import median

import trial
from service import HERE, METHODS, PATHS, PacketSet, require, source

# isort: split
from native import compare
from packets import OUTPUT, STRIDE, page, quadrature
from review import check_trace, encode, percentile, positive, read_tensors, sensors


def cases(validation):
    for name, packets in trial.capture.checks(validation, True):
        yield name, packets, None
    for index in range(9, 13):
        packets = page(index)
        for b in ((1, 256), (256, 1))[index % 2]:
            yield f"{index}-{b}", packets[:b], index


def outputs(entry, packet, methods, tensors, used):
    require(
        all(entry[k] == packet.data[k] for k in ("name", "input", "sizes", "hashes")),
        "packet",
    )
    require(bool(entry["fallback_ns"]) == bool(packet.batch.host), "fallback")
    methods = list(methods)
    if "times" not in entry:
        methods.append("sim")
    error = [0.0] * 5
    expected = set()
    for changed, tag in enumerate(("fixed", "new")):
        for train, kind in enumerate(("target", "step")):
            for method in methods:
                key = f"{method}_{tag}_{kind}"
                expected.add(key)
                digest = entry["outputs"][key]
                used.add(digest)
                if method == "four":
                    require(
                        digest == entry["outputs"][f"one_{tag}_{kind}"],
                        "worker mismatch",
                    )
                b = packet.new if changed else packet.batch
                result = compare(b, packet.truth[changed], tensors[digest], train)
                for i, value in enumerate(result[: 2 if train else 3]):
                    j = 3 * train + i
                    error[j] = max(error[j], value)
    require(expected == entry["outputs"].keys(), "output set")
    return error


def pairs(entry, methods, page_id, times, positions, clock):
    b = entry["input"]["batch"]
    it = iter(entry["times"])
    groups = defaultdict(list)
    paths = list(PATHS)
    for k, order in enumerate(permutations(methods)):
        values = {}
        at = (page_id + k) % len(paths)
        for method in order:
            for path in paths[at:] + paths[:at]:
                index, m, p, r = next(it)
                require((index, m, p) == (k, method, path), "order")
                if m == "gpu":
                    tag = "new" if path == "reuse" else "fixed"
                    check_trace(r, entry["outputs"][f"gpu_{tag}_step"])
                    if clock:
                        require(clock[-1] < r["start_ns"], "overlap")
                    clock.extend((r["start_ns"], r["end_ns"]))
                else:
                    positive([r["group_ns"], r["warm_ns"]], 2)
                    positive(r["wall_ns"], 5)
                times[b, m, p].append(r)
                values[m, p] = median(r["wall_ns"])
        for p in PATHS:
            cpu = min(values[m, p] for m in order if m != "gpu")
            ratio = values["gpu", p] / cpu
            groups[p].append(ratio)
            positions[b, "-".join(order), p].append(ratio)
    require(next(it, None) is None, "extra times")
    return [median(groups[p]) for p in PATHS]


def audit(folder, validation):
    meta = json.loads((folder / "session.json").read_bytes())
    require(meta["sources"] == trial.sources(), "source")
    require(
        meta["validation"]
        == (sha256(validation.read_bytes()).hexdigest() if validation else None),
        "validation",
    )
    require(meta["allowed"] == meta["placements"] == 4, "worker placement")
    device = meta["device"]
    require(device["source"] == sha256(source()).hexdigest(), "CUDA source")
    quad = quadrature(True)
    require(meta["quad"] == sha256(quad).hexdigest(), "table")
    tensors = read_tensors(folder / "outputs.bin", meta["tensors"])
    used, window, primary = set(), [], []
    times, positions, first = defaultdict(list), defaultdict(list), defaultdict(list)
    pages = [
        [
            "page",
            "roots",
            "device",
            "tickets",
            "paid",
            "draw_us",
            "encode_us",
            "state_B",
            "plan_B",
            "replies_B",
            "download_B",
            "allocated_B",
            "setup_us",
            "host",
            "fresh",
            "reuse",
            "cache",
        ]
    ]
    errors = [["case", "target", "value", "mass", "logits", "scalar"]]
    entries = meta["checks"] + meta["trials"]
    for (name, rows, index), entry in zip(cases(validation), entries, strict=True):
        req = PacketSet(name, rows, {})
        b, n = len(rows), req.batch.count
        methods = METHODS if n > 1 else ("one", "gpu")
        require(("times" in entry) == (index is not None), "trial kind")
        errors.append([name, *outputs(entry, req, methods, tensors, used)])
        sizes = entry["sizes"]
        expected = sum(sizes.values()) + 8 * (len(quad) + n * (2 * OUTPUT + STRIDE))
        require(expected == entry["allocated"], "buffer count")
        require(set(methods) == entry["first_ns"].keys(), "first use")
        for m in methods:
            positive(entry["first_ns"][m], 5)
        if index is None:
            continue
        positive(
            [
                entry[k]
                for k in ("draw_ns", "encode_ns", "device_setup_ns", "host_setup_ns")
            ],
            4,
        )
        for m in methods:
            first[b, m].append(entry["first_ns"][m])
        ratios = pairs(entry, methods, index, times, positions, window)
        if b == 256:
            primary.append(ratios[1] if b == n else None)
        pages.append(
            [
                index,
                b,
                n,
                entry["input"]["tickets"],
                entry["input"]["paid"],
                entry["draw_ns"] / 1000,
                entry["encode_ns"] / 1000,
                sizes["state"],
                sizes["plan"],
                sizes["reply"],
                8 * n * OUTPUT,
                expected,
                entry["device_setup_ns"] / 1000,
                *ratios,
            ]
        )
    require(used == tensors.keys(), "unreferenced tensors")
    latency = [
        [
            "roots",
            "method",
            "path",
            "calls",
            "median_us",
            "p95_us",
            "p99_us",
            "max_us",
            "group_us",
            "event_us",
        ]
    ]
    for (b, m, p), traces in sorted(times.items()):
        xs = [x / 1000 for trace in traces for x in trace["wall_ns"]]
        events = median(t["event_ns"] for t in traces) / 3000 if m == "gpu" else "NA"
        latency.append(
            [
                b,
                m,
                p,
                len(xs),
                median(xs),
                percentile(xs, 95),
                percentile(xs, 99),
                max(xs),
                median(t["group_ns"] for t in traces) / 3000,
                events,
            ]
        )
    prep = [
        ["roots", "method", "teacher_us", "host_us", "fresh_us", "reuse_us", "cache_us"]
    ]
    for (b, m), rows in sorted(first.items()):
        prep.append([b, m, *(median(xs) / 1000 for xs in zip(*rows, strict=True))])
    orders = [["roots", "order", *PATHS]]
    for b, order in sorted({(b, o) for b, o, _ in positions}):
        orders.append([b, order, *(median(positions[b, order, p]) for p in PATHS)])
    passed = (
        all(x is not None and x <= 1.15 for x in primary)
        and sum(x <= 0.9 for x in primary) >= 3
    )
    result = [
        [
            "pages",
            "resident",
            "within",
            "pass",
            "startup_ms",
            "driver",
            "samples",
            "busy_pct",
            "peak_pct",
            "sampled_MiB",
            "median_MHz",
        ],
        [
            len(primary),
            sum(x is not None for x in primary),
            sum(x is not None and x <= 0.9 for x in primary),
            int(passed),
            meta["startup_ns"] / 1e6,
            *sensors(folder / "sensors.csv", window),
        ],
    ]
    return {
        "pages": pages,
        "errors": errors,
        "latency": latency,
        "first": prep,
        "orders": orders,
        "decision": result,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description=__doc__,
        usage="audit.py --records DIR [--validation FILE] [--output NEW_DIR]",
    )
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--validation", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.output is None:
        for line in (HERE / "records.sha256").read_text().splitlines():
            digest, name = line.split("  ")
            require(
                sha256((args.records / name).read_bytes()).hexdigest() == digest, name
            )
    tables = audit(args.records, args.validation)
    if args.output:
        args.output.mkdir()
    for name, rows in tables.items():
        file = name + ".tsv"
        if args.output:
            (args.output / file).write_bytes(encode(rows))
        else:
            require((HERE / file).read_bytes() == encode(rows), file)
    print(encode(tables["decision"]).decode(), end="")
