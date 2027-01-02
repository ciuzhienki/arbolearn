"""Restore the exploratory CSVs or run the standard live two-build gate."""

import argparse
import csv
import hashlib
import io
import random
import sys
from itertools import combinations
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
# Shuffle seed, block count, samples per block, initial worker order, raw CSV.
BUILDS = {
    "50": (
        241577,
        11,
        17,
        ("48", "50"),
        "508b4918068cca393a48dff7024fffca81faad1a4038f05aba9a65ba977c6c2e",
    ),
    "51": (
        131303,
        10,
        13,
        ("48", "50", "51"),
        "2b2831af2240961968ccd871f369be85bf04256dff3186eecc9c5b8080f93a3e",
    ),
    "52": (
        851720,
        11,
        15,
        ("48", "50", "52"),
        "18df24dcd85c649a4a18534905bd52cdccdd0c8a80cb7d0a6758e5824fe4f464",
    ),
}
PROJECTIONS = {
    "cb58": (
        819207,
        13,
        23,
        ("native", "native58"),
        "7895da76b914f91a087926b8e27009b448bd4b0b128656aee1e0d52f97ee4953",
    ),
    "cost58": (
        819207,
        13,
        23,
        ("anative", "anative58"),
        "25a5187d01acec150f8d822d086324cf5a17d261202dcd16d5c6d51a31e34659",
    ),
    "cb60": (
        834700,
        13,
        21,
        ("native", "native58", "native59", "native60"),
        "4dcfadf951423c3db1275ce4f507f8f15d67d99a336e0a8b45f589e5e754ad1c",
    ),
}
RUNS = BUILDS | PROJECTIONS


def read(name, header):
    with (HERE / name).open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != header.split():
            raise ValueError(f"unexpected header in {name}")
        yield from reader


def restore(run, cases, rows):
    seed, count, _, builds, digest = RUNS[run]
    grouped = run in PROJECTIONS
    vectors = {}
    for key in cases:
        for build in builds:
            row = next(rows, [])
            if len(row) != (7 if grouped else 8) or row[:3] != [run, key, build]:
                raise ValueError(f"expected run {run}, case {key}, build {build}")
            columns = [s.split() for s in row[3:]]
            if any(len(c) != count for c in columns):
                raise ValueError(f"wrong number of blocks for {row[:3]}")
            if grouped:
                # Both ranks select a single timed group. The original driver divided its integer duration by the number of searches.
                batch, budget = map(int, cases[key][:2])
                size = max(1, 1800 // (batch * budget))
                columns = [[str(int(v) / size) for v in c] for c in columns]
                columns.insert(0, [None] * count)
            vectors[key, build] = columns

    # The driver shuffled each list in place, carrying its order between blocks.
    rng = random.Random(seed)
    order, workers = list(cases), list(builds)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(
        [
            "batch",
            "budget",
            "width",
            "actions",
            "rule",
            "checksum",
            "block",
            "rank",
            "build",
            "cpu_med",
            "cpu_p95",
            "med",
            "p95",
        ]
    )
    for block in range(count):
        rng.shuffle(order)
        for slot, key in enumerate(order):
            rng.shuffle(workers)
            for rank, build in enumerate(workers):
                position, *times = (c[block] for c in vectors[key, build])
                if not grouped and position != str(slot * len(workers) + rank):
                    raise ValueError(f"unexpected order in run {run}, block {block}")
                name = build if grouped else f"native{build}"
                writer.writerow([*cases[key], block, rank, name, *times])
    raw = stream.getvalue().encode()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"raw CSV mismatch in run {run}")
    return raw, vectors


def projection_groups(cases, ratios):
    groups = {"new widths": [], "other widths": [], "255 x 64": []}
    for case, ratio in zip(cases.values(), ratios, strict=True):
        changed = any(int(n) in (3, 5, 6, 7) for n in case[2:4])
        groups["new widths" if changed else "other widths"].append(ratio)
        if case[:4] == ["255", "64", "5", "5"]:
            groups["255 x 64"].append(ratio)
    for label, values in groups.items():
        print(
            f"    {label}  median {median(values):.4f}  "
            f"faster {sum(r < 1 for r in values)}/{len(values)}"
        )


def summarize(run, cases, vectors):
    _, count, samples, builds, _ = RUNS[run]
    print(f"Run {run}, {count} blocks of {samples} samples")
    for base, test in combinations(builds, 2):
        for column, metric in enumerate(
            ("CPU P50", "CPU P95", "Wall P50", "Wall P95"), 1
        ):
            ratios = []
            for key in cases:
                a, b = (vectors[key, build][column] for build in (test, base))
                ratios.append(
                    median(float(x) / float(y) for x, y in zip(a, b, strict=True))
                )
            worst = max(zip(cases, ratios, strict=True), key=lambda item: item[1])[0]
            print(
                f"  {test}/{base} {metric:8}  median {median(ratios):.4f}  "
                f"range {min(ratios):.4f} to {max(ratios):.4f}  "
                f"above one {sum(r > 1 for r in ratios)}  largest at case {worst}"
            )
            if run in PROJECTIONS and metric == "Wall P50":
                projection_groups(cases, ratios)


def measure(cases, baseline, output):
    """Register the archived shapes only in this process, keeping each input seed."""
    sys.path.insert(0, str(HERE.parents[4] / "crates/device/bench"))
    from _regression.workloads import ALL_CASES, Case, Tree
    from regression import main as gate

    panels = {777: {}, 52441: {}}
    for key, (batch, budget, width, actions, rule, _) in cases.items():
        binary = width == "2"
        tree = Tree(
            rule.removeprefix("root-"),
            int(width),
            int(actions),
            0 if rule.startswith("root-") else 16,
        )
        panels[777 if binary else 52441][f"build-{key}"] = Case(
            "affine-shuffled" if binary else "affine-random",
            int(batch),
            int(budget),
            True,
            tree=tree,
        )
    output.mkdir(parents=True)
    status = 0
    for seed, panel in panels.items():
        ALL_CASES.update(panel)
        options = ["--native-only", "--against-native", str(baseline), "--gate"]
        options += ["--seed", str(seed), "--blocks", "16", "--repeat", "41"]
        path = output / f"panel-{seed}.json"
        status |= gate([*options, "--json", str(path), "--case", *panel])
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--raw", choices=RUNS, help="write one original CSV to stdout")
    mode.add_argument("--projections", action="store_true", help="compare CPU kernels")
    mode.add_argument("--measure", type=Path, nargs=2, metavar=("BASELINE", "NEW_DIR"))
    args = parser.parse_args()
    cases = {}
    for key, *case in read(
        "cases.csv", "case batch budget width actions rule output_sha256"
    ):
        if key != str(len(cases)) or len(case) != 6:
            raise ValueError("invalid case manifest")
        cases[key] = case
    if len(cases) != 52:
        raise ValueError("incomplete case manifest")
    if args.projections or args.raw in PROJECTIONS:
        runs = PROJECTIONS
        rows = read(
            "../projections/blocks.csv",
            "run case build cpu_p50_group_ns cpu_p95_group_ns wall_p50_group_ns wall_p95_group_ns",
        )
    else:
        runs = BUILDS
        rows = read(
            "blocks.csv",
            "run case build position cpu_p50_ns cpu_p95_ns wall_p50_ns wall_p95_ns",
        )
    restored = {run: restore(run, cases, rows) for run in runs}
    if next(rows, None) is not None:
        raise ValueError("unexpected extra block rows")
    if args.measure:
        return measure(cases, *args.measure)
    if args.raw:
        sys.stdout.buffer.write(restored[args.raw][0])
    else:
        for run, (_, vectors) in restored.items():
            summarize(run, cases, vectors)
    return 0


if __name__ == "__main__":
    sys.exit(main())
