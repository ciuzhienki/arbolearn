"""Replay signed targets and verify the paired resident comparisons offline."""
# usage: review.py --records DIR [--validation FILE] [--output NEW_DIR]

import argparse
import csv
import json
import math
from array import array
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from statistics import mean, median

from capture import PATHS, checks, source, sources
from native import MODES, Batch, compare
from packets import (
    CAP,
    HERE,
    HIGH,
    LOW,
    OUTPUT,
    STRIDE,
    K,
    page,
    quadrature,
    reference,
    require,
)


def overflow(pooled, roots):
    """A batch falls back if at least one root needs a longer ticket buffer."""
    s = Fraction(LOW, HIGH)
    if pooled:
        n = K * CAP
        p = sum(math.comb(n, k) * s**k * (1 - s) ** (n - k) for k in range(K))
    else:
        p = 1 - (1 - (1 - s) ** CAP) ** K
    return -math.expm1(roots * math.log1p(-float(p)))


def read_tensors(path, lengths):
    tensors = {}
    with path.open("rb") as f:
        for digest, size in sorted(lengths.items()):
            require(
                0 < size <= 256 * OUTPUT * 8 and size % (OUTPUT * 8) == 0, "output size"
            )
            data = f.read(size)
            require(
                len(data) == size and sha256(data).hexdigest() == digest,
                "output tensor",
            )
            tensors[digest] = array("d", data)
        require(not f.read(1), "unexpected trailing output")
    return tensors


def positive(xs, length):
    require(len(xs) == length and all(type(x) is int and x > 0 for x in xs), "duration")


def check_trace(trace, digest):
    positive(trace["wall_ns"], 5)
    positive(trace["warm_ns"], 1)
    positive([trace["group_ns"], trace["event_ns"]], 2)
    require(trace["warm_digest"] == digest, "timing digest")
    a, b, c, d, e = (
        trace[k + "_ns"] for k in ("start", "measured", "finish", "events", "end")
    )
    require(0 < a < b < c < d < e, "timestamp order")
    require(sum(trace["wall_ns"]) <= c - b and trace["group_ns"] == e - d, "elapsed")


def timing(record, group, rows, window):
    result = defaultdict(list)
    for path in PATHS[:2]:
        stat = record["host"][path]
        positive(stat["wall_ns"], 5)
        positive([stat["warm_ns"], stat["group_ns"]], 2)
        rows[group, path, "host"].append(stat)
    for direction in ("up_ns", "down_ns"):
        positive(record["copies"][direction], 5)
    paths = list(PATHS)
    expected = []
    for index, order in enumerate(permutations(MODES)):
        for name in order:
            for path in paths:
                expected.append([index, name, path])
        paths = paths[1:] + paths[:1]
    require([r[:3] for r in record["times"]] == expected, "timing order")
    for index, name, path, trace in record["times"]:
        key = name + ("_target" if path == "target" else "_step")
        check_trace(trace, record["answers"][key])
        if window:
            require(trace["start_ns"] > window[-1], "overlapping trials")
        window.extend([trace["start_ns"], trace["end_ns"]])
        rows[group, path, name].append(trace)
        result[name, path].append(median(trace["wall_ns"]))
    ratios = []
    for path in PATHS:
        pairs = zip(*(result[name, path] for name in MODES), strict=True)
        ratios.append(median(warp / min(row, fold) for row, fold, warp in pairs))
    return ratios


def agreement(record, batch, tensors, probe, used):
    truth = [reference(p) for p in batch.packets]
    errors = [0.0] * 5
    methods = ["host", *MODES]
    if probe:
        methods.extend(f"sim_{name}" for name in MODES)
    keys = {f"{m}_{p}" for p in PATHS[:2] for m in methods}
    require(keys == set(record["answers"]), "answer set")
    for key, digest in record["answers"].items():
        used.add(digest)
        train = key.endswith("_step")
        for i, err in enumerate(
            compare(batch, truth, tensors[digest], train)[: 2 if train else 3]
        ):
            k = 3 * int(train) + i
            errors[k] = max(errors[k], err)
    negatives = sum(min(pair[0][:-1]) < 0 for pair in truth)
    outside = sum(abs(pair[0][-1]) > 1 for pair in truth)
    return [len(truth), batch.count, negatives, outside, *errors]


def percentile(xs, percent):
    return sorted(xs)[math.ceil(len(xs) * percent / 100) - 1]


def latency(rows):
    data = [
        [
            "group",
            "path",
            "method",
            "calls",
            "median_us",
            "p95_us",
            "p99_us",
            "max_us",
            "group_us",
            "event_us",
        ]
    ]
    for (group, path, method), traces in sorted(rows.items()):
        calls = [x / 1000 for r in traces for x in r["wall_ns"]]
        groups = median(r["group_ns"] for r in traces) / 3000
        events = (
            median(r["event_ns"] for r in traces) / 3000 if method != "host" else "NA"
        )
        data.append(
            [
                group,
                path,
                method,
                len(calls),
                median(calls),
                percentile(calls, 95),
                percentile(calls, 99),
                max(calls),
                groups,
                events,
            ]
        )
    return data


def sensors(path, window):
    with path.open() as f:
        samples = list(csv.DictReader(f, skipinitialspace=True))
    require(bool(samples), "telemetry missing")
    drivers = {r["driver_version"] for r in samples}
    require(len(drivers) == 1, "driver changed")
    selected = [r for r in samples if window[0] <= int(r["received_ns"]) <= window[-1]]
    if not selected:
        return [drivers.pop(), 0, "NA", "NA", "NA", "NA"]
    busy = [int(r["utilization.gpu"]) for r in selected]
    return [
        drivers.pop(),
        len(selected),
        mean(busy),
        max(busy),
        max(int(r["memory.used"]) for r in selected),
        median(int(r["clocks.current.sm"]) for r in selected),
    ]


def measurements(meta, pooled, table, folder, window):
    cpu = meta["cpu"]
    gpu = meta["device"]
    require(gpu["source"] == sha256(source(pooled)).hexdigest(), "kernel source")
    require(
        set(gpu["functions"]) == {"ticket_" + m for m in (*MODES, "step")}, "kernels"
    )
    require(
        gpu["options"][2:] == ["--fmad=false", "--prec-div=true", "--prec-sqrt=true"],
        "compiler flags",
    )
    table.append(
        [
            "pooled" if pooled else "fixed",
            cpu["architecture"],
            cpu["model"],
            cpu["compiler"],
            cpu["python"],
            gpu["device"],
            gpu["nvrtc"],
            meta["device_ns"] / 1e6,
            gpu["compile_ns"] / 1e6,
            gpu["load_ns"] / 1e6,
            *sensors(folder / "sensors.csv", window),
        ]
    )


def cases(pooled, validation):
    for label, packets in checks(validation, pooled):
        yield label, packets, None
    for index in (2, 4, 6, 7, 8) if pooled else range(6):
        rows = page(index)
        batches = (256,) if pooled else [(1, 256), (256, 1)][index % 2]
        for b in batches:
            yield f"{index}-{b}", rows[:b], index


def review(folder, validation):
    latencies, quality, tests = defaultdict(list), defaultdict(list), defaultdict(list)
    tables = {
        "pages": [
            [
                "layout",
                "page",
                "requested",
                "device",
                "tickets",
                "paid",
                "longest",
                "pack_us",
                "fallback_us",
                "buffers_B",
                "setup_us",
                "up_us",
                "down_us",
                "target_ratio",
                "step_ratio",
                "transfer_ratio",
            ]
        ],
        "agreement": [
            [
                "group",
                "roots",
                "device",
                "negative",
                "outside",
                "target",
                "value",
                "mass",
                "logits",
                "scalar",
            ]
        ],
        "decision": [
            [
                "layout",
                "batch",
                "pages",
                "resident",
                "within",
                "need",
                "median_ratio",
                "worst_ratio",
                "pass",
                "fallback_chance",
            ]
        ],
        "device": [
            [
                "layout",
                "architecture",
                "cpu",
                "compiler",
                "python",
                "gpu",
                "nvrtc",
                "init_ms",
                "compile_ms",
                "load_ms",
                "driver",
                "samples",
                "busy_pct",
                "peak_pct",
                "sampled_MiB",
                "median_MHz",
            ]
        ],
    }
    for pooled in (False, True):
        label = "pooled" if pooled else "fixed"
        work = folder / label
        meta = json.loads((work / "session.json").read_bytes())
        require(
            meta["sources"] == sources() and meta["pooled"] is pooled, "study source"
        )
        check = sha256(validation.read_bytes()).hexdigest() if validation else None
        require(meta["validation"] == check, "validation packets")
        quad = quadrature(pooled)
        require(meta["quad"] == sha256(quad).hexdigest(), "quadrature")
        tensors = read_tensors(work / "outputs.bin", meta["tensors"])
        used, window, prefixes = set(), [], {}
        records = meta["probes"] + meta["trials"]
        for rec, (name, packets, index) in zip(
            records, cases(pooled, validation), strict=True
        ):
            batch = Batch(packets, pooled)
            require(
                rec["name"] == name and rec["inputs"] == batch.describe(),
                "request data",
            )
            b, active = len(packets), batch.count
            require(0 <= rec["fallback_ns"] < rec["setup_ns"], "setup")
            require(bool(rec["fallback_ns"]) == (b != active), "fallback")
            memory = rec["memory"]
            size = 8 * (len(quad) + active * (OUTPUT + STRIDE))
            require(
                memory["allocated"] == size and memory["setup_ns"] > 0, "buffer size"
            )
            if index is None:
                group = label + "_" + name
                require("times" not in rec, "timing on probe")
            else:
                group = (
                    f"fixed_{active}"
                    if not pooled
                    else ("pooled_known" if index < 6 else "pooled_new")
                )
                ratios = timing(rec, group, latencies, window)
                info = rec["inputs"]
                tables["pages"].append(
                    [
                        label,
                        index,
                        b,
                        active,
                        info["tickets"],
                        info["paid"],
                        info["max_length"],
                        (rec["setup_ns"] - rec["fallback_ns"]) / 1000,
                        rec["fallback_ns"] / 1000,
                        size,
                        memory["setup_ns"] / 1000,
                        median(rec["copies"]["up_ns"]) / 1000,
                        median(rec["copies"]["down_ns"]) / 1000,
                        *ratios,
                    ]
                )
                if not pooled or index >= 6:
                    tests[label, b].append(ratios[1] if active == b else None)
                if not pooled and batch.indices[0] == 0:
                    for key, digest in rec["answers"].items():
                        prefix = tensors[digest][:OUTPUT].tobytes()
                        require(
                            prefixes.setdefault((index, key), prefix) == prefix,
                            "first root",
                        )
            quality[group].append(agreement(rec, batch, tensors, index is None, used))
        require(used == tensors.keys(), "unreferenced tensor")
        measurements(meta, pooled, tables["device"], work, window)
    for (key, b), entries in sorted(tests.items()):
        ratios = [x for x in entries if x is not None]
        needed = 5 if key == "fixed" else 3
        passes = sum(r <= 0.8 for r in ratios)
        tables["decision"].append(
            [
                key,
                b,
                len(entries),
                len(ratios),
                passes,
                needed,
                median(ratios),
                max(ratios),
                int(passes >= needed),
                overflow(key == "pooled", b),
            ]
        )
    for group, data in sorted(quality.items()):
        values = [
            sum(c) if i < 4 else max(c) for i, c in enumerate(zip(*data, strict=True))
        ]
        tables["agreement"].append([group, *values])
    tables["latency"] = latency(latencies)
    return tables


def encode(rows):
    def field(value):
        return f"{value:.9g}" if isinstance(value, float) else str(value)

    return "".join("\t".join(map(field, row)) + "\n" for row in rows).encode()


def verify_records(folder):
    rows = (HERE / "records.sha256").read_text().splitlines()
    names = {
        f"{layout}/{f}"
        for layout in ("fixed", "pooled")
        for f in ("session.json", "sensors.csv", "outputs.bin")
    }
    names.add("compatibility.json")
    for line in rows:
        digest, name = line.split("  ")
        require(name in names, "record inventory")
        names.remove(name)
        require(sha256((folder / name).read_bytes()).hexdigest() == digest, name)
    require(not names, "incomplete inventory")
    rec = json.loads((folder / "compatibility.json").read_bytes())
    require(
        rec["source_after"] == sources() and rec["before"] == rec["after"],
        "fixed layout changed",
    )
    meta = json.loads((folder / "fixed/session.json").read_bytes())
    full = [r for r in meta["trials"] if r["inputs"]["batch"] == 256]
    for row in meta["probes"] + full:
        old = rec["before"][row["name"]]
        require(row["inputs"]["digest"] == old["input"], "earlier input")
        for key, digest in row["answers"].items():
            if key.startswith(("host_", "sim_")):
                require(old["answers"][key] == digest, "earlier output")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description=__doc__,
        usage="review.py --records DIR [--validation FILE] [--output NEW_DIR]",
    )
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--validation", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if not args.output:
        verify_records(args.records)
    data = review(args.records, args.validation)
    if args.output:
        args.output.mkdir()
    for key, rows in data.items():
        filename = key + ".tsv"
        if args.output:
            (args.output / filename).write_bytes(encode(rows))
        else:
            require((HERE / filename).read_bytes() == encode(rows), filename)
    print(encode(data["decision"]).decode(), end="")
