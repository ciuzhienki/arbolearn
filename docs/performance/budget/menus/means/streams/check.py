"""Verify the two branch_streams panels and recompute all paired comparisons."""

import argparse
import csv
import io
import random
from collections import defaultdict
from hashlib import sha256
from itertools import product, zip_longest
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
MODES = ["observe", "counted", "merge"]
READS = ["final", "each"]
CASES = ["fixed", "signed", "range", "extreme"]
SHAPES = [(2, 5), (257, 7), (17, 127), (8192, 4)]
KEY = ["mode", "read", "case", "streams", "updates", "repeats", "visits", "snapshots"]
ORIGINALS = {
    75: "4e3934b3a7ab5518d1a73373343eb29a9c2ef6fcffd888bcaac38e3b6bfbf2dd",
    79: "dce5f3784a693c6aeec25333fa2fedfaf0c55a0cd98a2c8541179baafb6a2aa5",
}


def schedule(panel):
    rng = random.Random(221275)
    cells = list(product(MODES, READS, CASES, SHAPES))
    arms = [70, 75] if panel == 75 else [70, 75, 79]
    for pair in range(6):
        rng.shuffle(cells)
        for mode, read, case, (streams, updates) in cells:
            rng.shuffle(arms)
            repeats = max(1, 5000 // (streams * updates))
            visits = updates * (4 if mode == "merge" else 1)
            if mode == "counted":
                # The input tape restarts after 64 updates.
                visits = sum(1 + i % 64 % 7 for i in range(updates))
            snapshots = streams * (updates if read == "each" else 1)
            cell = (
                mode,
                read,
                case,
                streams,
                updates,
                repeats,
                streams * visits,
                snapshots,
            )
            for rank, build in enumerate(arms):
                yield (panel, pair, rank, build), cell


def read():
    groups = defaultdict(lambda: defaultdict(list))
    digests = {}
    # Unpack every block in launch order and recover the original CSVs byte for byte.
    original = {panel: io.StringIO() for panel in ORIGINALS}
    writers = {panel: csv.writer(file) for panel, file in original.items()}
    meta = KEY + ["digest", "peak_kib"]
    order = ["round", "rank", "build"]
    for writer in writers.values():
        writer.writerow(meta + ["block", "ns"] + order)
    with (HERE / "runs.csv").open(newline="", encoding="utf-8") as source:
        rows = csv.reader(source)
        header = ["panel", *order, *meta, *(f"ns{i}" for i in range(5))]
        if next(rows, None) != header:
            raise ValueError("unknown header")
        launches = (run for panel in ORIGINALS for run in schedule(panel))
        for line, (expected, row) in enumerate(zip_longest(launches, rows), 2):
            if not expected or not row or len(row) != len(header):
                raise ValueError(f"unexpected or incomplete row at line {line}")
            launch, cell = expected
            panel, _, _, build = launch
            if row[:12] != list(map(str, launch + cell)):
                raise ValueError(f"wrong workload or order at line {line}")
            if digests.setdefault(cell, row[12]) != row[12]:
                raise ValueError(f"output mismatch at line {line}")
            peak, *times = map(int, row[13:])
            if min(peak, *times) <= 0:
                raise ValueError(f"invalid measurement at line {line}")
            groups[cell][panel, build].append((peak, times))
            for i, ns in enumerate(row[14:]):
                writers[panel].writerow(row[4:14] + [i, ns] + row[1:4])
    for panel, file in original.items():
        if sha256(file.getvalue().encode()).hexdigest() != ORIGINALS[panel]:
            raise ValueError(f"changed measurements in panel {panel}")
    return groups


def compare(cell, runs):
    data = dict(zip(KEY, cell, strict=True))
    centers = {key: [median(ts) for _, ts in rows] for key, rows in runs.items()}
    for build in (70, 75):
        peaks, samples = zip(*runs[75, build])
        ns = median(centers[75, build]) / data["repeats"]
        data[f"median_ns_{build}"] = ns
        data[f"p95_ns_{build}"] = (
            sorted(t for ts in samples for t in ts)[28] / data["repeats"]
        )
        data[f"mvisits_s_{build}"] = 1000 * data["visits"] / ns
        data[f"median_kib_{build}"] = median(peaks)
        data[f"max_kib_{build}"] = max(peaks)
    data["p95_ratio"] = data["p95_ns_75"] / data["p95_ns_70"]
    for panel, old, new, label in (
        (75, 70, 75, "latency_75_over_70"),
        (79, 70, 75, "repeat_75_over_70"),
        (79, 75, 79, "latency_79_over_75"),
    ):
        pairs = zip(centers[panel, old], centers[panel, new], strict=True)
        ratios = [b / a for a, b in pairs]
        data[label] = median(ratios)
        data[f"{label}_wins"] = sum(r < 1 for r in ratios)
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="regenerate summary.csv")
    args = cli.parse_args()
    records = [compare(cell, rows) for cell, rows in sorted(read().items())]
    output = io.StringIO()
    writer = csv.DictWriter(output, records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    path = HERE / "summary.csv"
    if args.write:
        path.write_bytes(output.getvalue().encode())
    elif path.read_bytes() != output.getvalue().encode():
        raise ValueError("summary.csv mismatch")
    print(
        "group cells faster 75/70 p95 visits/s peak_change_KiB repeat75/70 faster79 79/75"
    )
    for name in ["all", *MODES, *READS, *CASES]:
        rows = [r for r in records if name in ("all", r["mode"], r["read"], r["case"])]
        print(
            name,
            len(rows),
            sum(r["latency_75_over_70"] < 1 for r in rows),
            round(median(r["latency_75_over_70"] for r in rows), 4),
            round(median(r["p95_ratio"] for r in rows), 4),
            round(median(r["mvisits_s_75"] / r["mvisits_s_70"] for r in rows), 4),
            median(r["median_kib_75"] - r["median_kib_70"] for r in rows),
            round(median(r["repeat_75_over_70"] for r in rows), 4),
            sum(r["latency_79_over_75"] < 1 for r in rows),
            round(median(r["latency_79_over_75"] for r in rows), 4),
        )


if __name__ == "__main__":
    main()
