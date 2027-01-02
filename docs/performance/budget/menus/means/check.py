"""Validate the frozen CPU panel and recompute all paired comparisons."""

import argparse
import csv
import io
import math
import random
from collections import defaultdict
from hashlib import sha256
from itertools import islice, product, zip_longest
from pathlib import Path
from statistics import median

from oracle import replay

HERE = Path(__file__).resolve().parent
ARCHIVE = "4250ffd79f8093c3b80803fc84575adb831040a17a6d48d251d247a140f408af"
MODES = ["tree", "halving", "sweep"]
CASES = ["fixed", "binary", "signed", "range", "near"]
SHAPES = [(2, 16, 3), (33, 16, 8), (257, 1, 4), (127, 5, 2), (8192, 4, 1)]
BLOCKS = 6
RUNS = 9
BUILD = [53, 57, 70]
KEY = ["mode", "case", "slots", "rounds", "roots", "repeats", "visits"]
CHECK = ["mismatches", "max_abs", "max_ulp", "order_pairs", "order_flips", "digest"]
ORDER = ["round", "rank", "build"]
RAW = KEY + CHECK + ["peak_kib", "block", "ns"] + ORDER
PACKED = KEY + CHECK + ["peak_kib"] + ORDER + [f"ns{i}" for i in range(BLOCKS)]
TIME = ["median_ns", "p95_ns", "mvisits_s", "median_peak_kib", "max_peak_kib"]


def schedule():
    rng = random.Random(121773)
    cells = list(product(MODES, CASES, SHAPES))
    builds = BUILD.copy()
    for pair in range(RUNS):
        rng.shuffle(cells)
        for mode, case, (slots, rounds, roots) in cells:
            rng.shuffle(builds)
            work = slots * rounds * roots
            repeats = max(1, (31000 if mode == "sweep" else 14000) // work)
            extra = ((slots + 1) // 2) * rounds * roots if mode == "halving" else 0
            cell = mode, case, slots, rounds, roots, repeats, work + extra
            for rank, build in enumerate(builds):
                yield cell, (pair, rank, build)


def read(path):
    with path.open(newline="", encoding="utf-8") as src:
        rows = csv.reader(src)
        header = next(rows, None)
        if header == PACKED:
            return list(rows)
        if header != RAW:
            raise ValueError("unknown sampled_means header")
        processes = []
        while group := list(islice(rows, BLOCKS)):
            meta = group[0][:14] + group[0][16:]
            if len(group) != BLOCKS or any(
                len(row) != len(RAW) or row[14] != str(i) or row[:14] + row[16:] != meta
                for i, row in enumerate(group)
            ):
                raise ValueError(f"inconsistent blocks before line {rows.line_num}")
            processes.append(meta + [row[15] for row in group])
        return processes


def verify(rows):
    panel = defaultdict(lambda: defaultdict(list))
    for line, (expected, row) in enumerate(zip_longest(schedule(), rows), 2):
        if not expected or not row or len(row) != len(PACKED):
            raise ValueError(f"incomplete or unexpected record at line {line}")
        key, order = expected
        if row[:7] + row[14:17] != list(map(str, key + order)):
            raise ValueError(f"unexpected workload or order at line {line}")
        build = order[-1]
        check, _, _ = replay(*key[:5], build == 53)
        actual = (int(row[7]), float(row[8]), *map(int, row[9:12]), row[12])
        if actual != check:
            raise ValueError(f"incorrect numerical result at line {line}")
        peak, times = int(row[13]), list(map(int, row[17:]))
        if min(peak, *times) <= 0:
            raise ValueError(f"invalid timing or peak at line {line}")
        panel[key][build].append((peak, times))
    return panel


def metrics(processes, repeats, visits):
    peaks, samples = zip(*processes)
    centers = [median(xs) / repeats for xs in samples]
    blocks = sorted(t / repeats for xs in samples for t in xs)
    center = median(centers)
    p95 = blocks[math.ceil(0.95 * len(blocks)) - 1]
    return (center, p95, 1000 * visits / center, median(peaks), max(peaks)), centers


def compare(cell, groups):
    data = dict(zip(KEY, cell, strict=True))
    medians = {}
    for build in BUILD:
        stats, medians[build] = metrics(groups[build], *cell[-2:])
        if build == 57:
            continue
        numbers, changes, below = replay(*cell[:5], build == 53)
        if build == 53:
            data["changed_survivors"] = changes
            data["below_cut"] = below
        fields = CHECK[:-1] + TIME
        for field, value in zip(fields, numbers[:-1] + stats, strict=True):
            data[f"{field}_{build}"] = value
    ratios = [b / a for a, b in zip(medians[53], medians[70], strict=True)]
    data["latency_ratio"] = median(ratios)
    data["p95_ratio"] = data["p95_ns_70"] / data["p95_ns_53"]
    data["faster_rounds"] = sum(r < 1 for r in ratios)
    data["latency_70_over_57"] = median(
        b / a for a, b in zip(medians[57], medians[70], strict=True)
    )
    return data


def table(header, rows):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def archive(rows):
    packed = table(PACKED, rows)
    if sha256(packed).hexdigest() != ARCHIVE:
        raise ValueError("changed process measurements")
    return packed


def summarize(panel):
    records = [compare(cell, panel[cell]) for cell in sorted(panel)]
    print(
        "group cells slots wrong flips pairs53 pairs70 changed below "
        "latency p95 throughput peak_delta_kib 70/57"
    )
    for name in ["all", *MODES, *CASES]:
        group = [r for r in records if name in ("all", r["mode"], r["case"])]
        counts = (
            "mismatches_53",
            "order_flips_53",
            "order_pairs_53",
            "order_pairs_70",
            "changed_survivors",
            "below_cut",
        )
        print(
            name,
            len(group),
            sum(r["roots"] * r["slots"] for r in group),
            *(sum(r[k] for r in group) for k in counts),
            round(median(r["latency_ratio"] for r in group), 4),
            round(median(r["p95_ratio"] for r in group), 4),
            round(median(r["mvisits_s_70"] / r["mvisits_s_53"] for r in group), 4),
            median(r["median_peak_kib_70"] - r["median_peak_kib_53"] for r in group),
            round(median(r["latency_70_over_57"] for r in group), 4),
        )
    return table(records[0], (row.values() for row in records))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", nargs="?", type=Path, default=HERE / "runs.csv")
    cli.add_argument("--write", action="store_true", help="regenerate archived tables")
    args = cli.parse_args()
    rows = read(args.source)
    panel = verify(rows)
    packed = archive(rows)
    for name, data in [("runs.csv", packed), ("summary.csv", summarize(panel))]:
        path = HERE / name
        if args.write:
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise ValueError(f"mismatch in {name}")


if __name__ == "__main__":
    main()
