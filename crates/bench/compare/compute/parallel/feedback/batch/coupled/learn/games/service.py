"""Split acquisition clocks, validate paired session counts and account for setup."""
# usage: python3 -BS service.py RAW OUTPUT [--pilot]

import argparse
import csv
import gzip
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import median

from effects import require
from material import PANELS, order

# isort: split
from positions import checksum, encode

PARTS = ("root", "plan", "successor", "finish")
COMMON = ("ready_ns", "generation_ns", "service_ns", "finish_ns")


def record(folder, index):
    meta = json.loads((folder / "session.json").read_text())
    require(meta["group"] == folder.name, "group")
    require(sum(meta[name] for name in COMMON) == meta["elapsed_ns"], "timing closure")
    with gzip.open(folder / "calls.jsonl.gz") as source:
        calls = list(map(json.loads, source))
    times = {"tickets": Counter(), "dense": Counter()}
    expected = [(t, arm) for t in range(3) for arm in order(index, t)]
    last = 0
    for (phase, arm), row in zip(expected, calls, strict=True):
        require((row["phase"], row["arm"]) == (phase, arm), "order")
        require(len(row["jobs"]) == len(row["roots"]) == 16, "width")
        clock = row["times"]
        require(
            clock[0] >= last
            and len(clock) == 5
            and all(a < b for a, b in pairwise(clock)),
            "wave order",
        )
        last = clock[-1]
        values = times[arm]
        values["total"] += clock[-1] - clock[0]
        for key, (u, v) in zip(PARTS, pairwise(clock), strict=True):
            values[key] += v - u
        values["labels"] += sum(len(job["ids"]) for job in row["jobs"])
        values["draws"] += sum(job["tickets"] for job in row["jobs"])
    overhead = meta["service_ns"] - sum(v["total"] for v in times.values())
    require(overhead >= 0, "controller")
    with (folder / "device.csv").open() as file:
        sensors = [list(map(float, line[1:])) for line in csv.reader(file)]
    require(sensors and all(len(s) == 6 for s in sensors), "sensors")
    controls = meta["ready_ns"] + meta["generation_ns"] + meta["finish_ns"]
    ratio = times["tickets"]["total"] / times["dense"]["total"]
    extra = (times["tickets"]["total"] + controls) / (
        times["dense"]["total"] + controls
    )
    paths = ["calls.jsonl.gz", "games.jsonl.gz", "device.csv", "session.json"]
    return {
        **times,
        **{k: meta[k] for k in COMMON},
        "ratio": ratio,
        "shared": extra,
        "overhead_ns": overhead,
        "rows": meta["stats"]["rows"],
        "batches": meta["stats"]["batches"],
        "elapsed_ns": meta["elapsed_ns"],
        "samples": len(sensors),
        "peaks": list(map(max, zip(*sensors, strict=True))),
        "hashes": {p: checksum(folder / p) for p in paths},
    }


def run(folder, out, pilot):
    jobs = [(f"{s}-{j:02}", j) for s, n in PANELS.items() for j in range(n)]
    rows = {tag: record(folder / tag, j) for tag, j in (jobs[:1] if pilot else jobs)}
    summary = {"groups": rows}
    n = len(rows)
    print("sessions", n, "samples", sum(v["samples"] for v in rows.values()))
    for s in ("tickets", "dense"):
        total = Counter()
        for v in rows.values():
            total.update(v[s])
        summary[s] = total
        print(s, dict(total))
    for field in ("elapsed_ns", *COMMON, "overhead_ns", "rows", "batches"):
        total = sum(v[field] for v in rows.values())
        print(field, total)
        summary[field] = total
    if not pilot:
        require(n == 32, "sessions")
        for key in ("ratio", "shared"):
            series = [v[key] for v in rows.values()]
            v = sorted(series)
            values = [
                v[9],
                median(v),
                v[22],
                v[-1],
                median(series[::2]),
                median(series[1::2]),
            ]
            summary[key] = values
            print(key, *values)
        summary["saving"] = summary["ratio"][1] < 0.9 and summary["ratio"][2] < 1.0
    with out.open("xb") as sink:
        sink.write(encode(summary))
    print(checksum(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--pilot", action="store_true")
    opt = cli.parse_args()
    run(opt.folder, opt.output, opt.pilot)
