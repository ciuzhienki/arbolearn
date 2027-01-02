"""Recompute compact return timings or replay both versions in a fresh directory."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path("crates/device/bench").resolve()))
from _regression.paired import apply_holm, compare_blocks, valid_block
from _timing import p95

HERE = Path(__file__).resolve().parent
PAIRS = HERE.parents[4] / "docs/performance/regression/compact/pairs.csv"
PANELS = 51
MODES = ("uniform", "ordered")
ORDER = ("AB", "BA", "BA", "AB") * 2
COLUMNS = ["mode", "block", "order", "worker", "ns"]
TRACE = ["value false a384b718abe3ed47", "value true 1d4f1935f59b391d"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def schedule():
    for mode in MODES:
        for block, order in enumerate(ORDER):
            for lane in order:
                yield mode, str(block), order, lane


def analyze(path):
    panels = {mode: {lane: [] for lane in "AB"} for mode in MODES}
    with path.open(newline="") as f:
        reader = csv.reader(f)
        require(next(reader, None) == COLUMNS, "wrong columns")
        for row, key in zip(reader, schedule(), strict=True):
            require(len(row) == 5 and tuple(row[:4]) == key, "wrong worker or order")
            values = list(map(int, row[-1].split()))
            require(valid_block(values, 31), "expected 31 positive times")
            panels[key[0]][key[-1]].append(values)
    for x, y in ("AB", "BA"):
        cases = {
            mode: {"paired": compare_blocks(p[y], p[x])} for mode, p in panels.items()
        }
        apply_holm(cases)
        for mode, case in cases.items():
            for metric, stats in case["paired"].items():
                q = statistics.median if metric == "median" else p95
                us = statistics.median(q(block) for block in panels[mode][y]) / (
                    PANELS * 1_000
                )
                print(
                    f"{mode} {metric} {y} {us:.3f} us/panel  {y}/{x} {stats['median_ratio']:.6f}  "
                    f"Holm p({y} slower) {stats['holm_p']:.6f}"
                )


def prepare(work):
    require(not work.is_relative_to(Path("src").resolve()), "work inside sources")
    work.mkdir(parents=True, exist_ok=False)
    verify = Path("crates/bench/compare/learning/replay/screen/verify.py")
    subprocess.run([sys.executable, "-BS", verify, work / "screen"], check=True)
    records = work / "screen/records.csv"
    require(
        hashlib.sha256(records.read_bytes()).hexdigest()
        == "f21bd41083ab7a6e1daac121764e43e5df30d0e76e59a642ad66854bd30bf07d",
        "changed validation input",
    )
    shutil.copyfile(records, work / "records.csv")
    paths = []
    for stem in ("rng", "root", "utility"):
        module = Path("src") / stem
        paths.append(module.with_suffix(".rs"))
        paths.extend(module.rglob("*.rs"))
    for path in paths:
        require(
            path.resolve() == path.absolute() and not path.is_symlink(),
            f"linked input {path}",
        )
        (work / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, work / path)
    patch = [
        "patch",
        "--batch",
        "--forward",
        "--fuzz=0",
        "-p1",
        "-i",
        HERE / "compact.patch",
    ]
    subprocess.run([*patch, "-R"], cwd=work, check=True)
    changed = {p.as_posix() for p in paths if p.read_bytes() != (work / p).read_bytes()}
    require(
        changed == {"src/root/_samples/total.rs", "src/root/_samples/bounded.rs"},
        "unexpected control sources",
    )
    shutil.copytree(work / "src", work / "control")
    subprocess.run(patch, cwd=work, check=True)
    require(
        all(p.read_bytes() == (work / p).read_bytes() for p in paths),
        "round trip failed",
    )
    for tree in ("src", "control"):
        (work / tree / "size_probe.rs").write_text(
            "// Temporary test crate. Both variants compile the production modules unchanged.\npub mod rng;\npub mod root;\npub mod utility;\n"
        )
    shutil.copyfile(HERE / "measure.rs", work / "measure.rs")


def run(work, cpu):
    allowed = os.sched_getaffinity(0)
    cpu = min(allowed) if cpu is None else cpu
    require(cpu in allowed, "choose an allowed logical CPU")
    compiler = ["rustc", "--edition=2024"]
    features = ["--cfg", 'feature="search"', "-A", "dead_code", "-A", "unused_imports"]
    library = ["--crate-name", "compact_probe", "--crate-type", "rlib", "-O"]
    for lane, tree in (("A", "control"), ("B", "src")):
        lib = f"libprobe{lane}.rlib"
        args = [*compiler, *features, *library, f"{tree}/size_probe.rs", "-o", lib]
        subprocess.run(args, cwd=work, check=True)
        link = [*compiler, "-O", "--extern", f"compact_probe={lib}"]
        for exe, extra in [("time", []), ("meter", ["--cfg", "meter"])]:
            args = [*link, *extra, "measure.rs", "-o", exe + lane]
            subprocess.run(args, cwd=work, check=True)
        meter = subprocess.check_output(
            [work / ("meter" + lane)], cwd=work, text=True, input=""
        )
        require(meter.splitlines()[2::2] == TRACE, "allocation probe result changed")
        (work / (lane + ".txt")).write_text(meter)
        print(lane, meter, sep="\n")
    try:
        os.sched_setaffinity(0, {cpu})
        with (work / "pairs.csv").open("x", newline="") as out:
            rows = csv.writer(out, lineterminator="\n")
            rows.writerow(COLUMNS)
            for mode, i, order, lane in schedule():
                result = subprocess.check_output(
                    [work / ("time" + lane)],
                    cwd=work,
                    text=True,
                    input=str(mode == "ordered").lower() + "\n",
                )
                lines = result.splitlines()
                require(
                    len(lines) == 4 and lines[1:3] == TRACE,
                    "timing probe result changed",
                )
                times = json.loads(lines[-1])
                require(valid_block(times, 31), "invalid timings")
                rows.writerow((mode, i, order, lane, " ".join(map(str, times))))
    finally:
        os.sched_setaffinity(0, allowed)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--replay", type=Path, help="new directory for both builds and results"
    )
    cli.add_argument("--prepare-only", action="store_true")
    cli.add_argument("--cpu", type=int)
    args = cli.parse_args()
    if args.replay:
        work = args.replay.resolve()
        prepare(work)
        if not args.prepare_only:
            run(work, args.cpu)
            analyze(work / "pairs.csv")
    elif args.cpu is not None or args.prepare_only:
        cli.error("--cpu and --prepare-only require --replay")
    else:
        analyze(PAIRS)


if __name__ == "__main__":
    main()
