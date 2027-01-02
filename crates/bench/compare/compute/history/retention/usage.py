"""Post hoc cost of one selected model in the paired blind fits."""

import argparse
import gzip
import struct
from collections import defaultdict
from pathlib import Path
from statistics import median

import program as p
from cross import split
from run import load_controls


def per_model(folder):
    p.require(
        split(folder) == (p.HERE / "architecture.tsv").read_text(), "unverified output"
    )
    selected = load_controls(folder)
    samples = defaultdict(list)
    roots = p.roots()
    for panel in p.BLIND:
        with gzip.open(folder / (panel + ".gz"), "rb") as f:
            for task, _, _, schedule, packet in p.jobs(panel, roots[panel], selected):
                count = sum(packet[45:])
                f.read(len(packet) + 12 + 30 + 6 * 32 + 480 * count)
                layout = struct.Struct(f"<{6 + 32 * count}Q")
                ticks = iter(layout.unpack(f.read(layout.size)))
                for (s, v), ids in schedule.items():
                    next(ticks)
                    for i in ids:
                        for t in p.m.BUDGETS:
                            row = [next(ticks) for _ in range(16)]
                            for name in p.FORECASTS:
                                j, a = p.choice(selected, (task, v, t), s, name)
                                if i == j:
                                    avg = row[2 * a] if a else 0
                                    samples[v, t, name].append(
                                        (row[0], avg, row[2 * a + 1], int(a != 0))
                                    )
    header = (
        "visible",
        "updates",
        "rule",
        "fits",
        "labels",
        "tables_bytes",
        "cell_updates",
        "likelihood_terms",
        "averaged",
        "online",
        "target",
        "eval",
        "train_ms",
        "readout_us",
        "eval_us",
        "total_ms",
    )
    rows = [header]
    for (v, t, name), runs in sorted(samples.items()):
        p.require(len(runs) == 6144, "deployment count")
        bank = 8 if name in ("M", "A") else 1
        train, avg, evaluate, averaged = zip(*runs, strict=True)
        rows.append(
            (
                v,
                t,
                name,
                len(runs),
                30 * v * t,
                2192 * bank,
                30 * v * t * bank,
                20 * v * t * 8 if name == "A" else 0,
                sum(averaged),
                30 * t,
                20 * (1 + t // 28),
                30,
                median(train) / 1e6,
                median(avg) / 1e3,
                median(evaluate) / 1e3,
                median(a + b + c for a, b, c, _ in runs) / 1e6,
            )
        )
    return p.text(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    args = parser.parse_args()
    p.require(
        p.manifest(args.records, p.FILES) == (p.HERE / "records.sha256").read_text(),
        "archive digest",
    )
    p.require(
        per_model(args.records) == (p.HERE / "usage.tsv").read_text(),
        "deployment costs",
    )
    print("Verified per-model costs")
