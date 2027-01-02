"""Check archived sweep timings, or build and replay all four versions on Linux."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path("crates/device/bench").resolve()))
from _regression.paired import apply_holm, interval, sign_probability

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[5] / "docs/performance/regression/sweeps/summary.csv"
LAYOUTS = {"default": [], "single": ["-C", "codegen-units=1"]}
VERSIONS = ("first", "owned", "frontier")
METRICS = ("p50", "p95")
TESTS = ("candidate", "aa", "bb")
HEADER = (
    ["version", "layout", "task", "api", "shape"]
    + [f"{m}_{k}_{v}" for m in METRICS for k in TESTS for v in ("ratio", "slower")]
    + [f"{m}_candidate_{bound}" for m in METRICS for bound in ("low", "high")]
)
TASKS = ("terminal", "scalar", "head16")
OPS = ("search", "recommend", "halving")
SHAPES = {
    "one": (1, 1, 1, 0, "seq", "fresh"),
    "solo": (1, 7, 9, 5, "slot", "fresh"),
    "tiny": (4, 1, 8, 0, "seq", "fresh"),
    "narrow": (7, 4, 1, 0, "shared", "fresh"),
    "ragged": (17, 3, 9, 13, "slot", "fresh"),
    "wide": (64, 1, 4, 0, "shared", "fresh"),
    "rounds": (33, 5, 3, 0, "seq", "fresh"),
    "broad": (127, 1, 1, 0, "seq", "fresh"),
    "tree": (8, 4, 4, 0, "seq", "cached"),
}
CASES = list(itertools.product(TASKS, OPS, SHAPES))
KEYS = ("A", "A2", "B", "B2")
PERM = list(itertools.permutations(KEYS))
ORDER = [PERM[(5 * i + 11) % 24] for i in range(24)]


def command(case, block, check=False):
    task, op, shape = case
    w, r, n, _, _, _ = SHAPES[shape]
    visits = n * (w * 4 + w // 3 if op == "halving" else w * r)
    freq = 72 if task == "head16" else 320
    k = min(96, max(1, freq // visits))
    return (
        " ".join(
            map(
                str,
                (
                    task,
                    op,
                    *SHAPES[shape],
                    731009 + 1009 * (block % 6),
                    0 if check else k,
                ),
            )
        )
        + "\n"
    )


def require(ok, message):
    if not ok:
        raise ValueError(message)


def summary(version, layout, rows):
    require(
        len(rows) == len(ORDER) and all(len(b) == len(CASES) for b in rows),
        "incomplete design",
    )
    for i, case in enumerate(CASES):
        out = [version, layout, *case]
        bounds = []
        for m in range(2):
            raw = [[lane[m] for lane in block[i]] for block in rows]
            paired = [math.sqrt((b / a) * (b2 / a2)) for a, a2, b, b2 in raw]
            limits = interval(paired, comparisons=len(CASES) * len(METRICS))
            require(limits is not None, "insufficient blocks for an interval")
            bounds.extend(f"{v:.10g}" for v in limits)
            for ratios in (
                paired,
                [a / a2 for a, a2, _, _ in raw],
                [b / b2 for _, _, b, b2 in raw],
            ):
                out.extend(
                    [f"{statistics.median(ratios):.10g}", sum(v > 1 for v in ratios)]
                )
        yield [*out, *bounds]


def analyze(path):
    with path.open(newline="") as f:
        source = csv.reader(f, strict=True)
        require(next(source, None) == HEADER, "invalid header")
        for version in VERSIONS:
            repeated = None
            for layout in LAYOUTS:
                tests = {k: {} for k in TESTS}
                for case in CASES:
                    row = next(source, [])
                    require(
                        len(row) == len(HEADER) and row[:5] == [version, layout, *case],
                        "unexpected case or columns",
                    )
                    it = iter(row[5:])
                    for m in METRICS:
                        for k in TESTS:
                            ratio = float(next(it))
                            slower = int(next(it))
                            require(
                                0 < ratio < math.inf and 0 <= slower <= len(ORDER),
                                "invalid ratio or count",
                            )
                            cell = tests[k].setdefault(case, {"paired": {}})
                            cell["paired"][m] = {
                                "ratio": ratio,
                                "p": sign_probability(slower, len(ORDER)),
                            }
                    for m in METRICS:
                        lo, hi = float(next(it)), float(next(it))
                        field = tests["candidate"][case]["paired"][m]
                        require(
                            0 < lo <= field["ratio"] <= hi < math.inf,
                            "inconsistent interval",
                        )
                        field["high"] = hi
                print(
                    version,
                    layout,
                    "slower",
                    *[f"{k}={len(apply_holm(t))}" for k, t in tests.items()],
                )
                values = tests["candidate"]
                print(
                    "upper bound at most 1.05",
                    sum(
                        f["high"] <= 1.05
                        for v in values.values()
                        for f in v["paired"].values()
                    ),
                )
                alarms = {
                    (case, m)
                    for case, item in values.items()
                    for m, field in item["paired"].items()
                    if field["regression"] and field["ratio"] > 1.05
                }
                repeated = alarms if repeated is None else repeated & alarms
                for group in ("fresh", *TASKS, *OPS, "tree", "settled"):
                    keep = []
                    for task, op, shape in CASES:
                        category = (
                            "tree"
                            if shape == "tree"
                            else "settled"
                            if op == "recommend" and SHAPES[shape][0] == 1
                            else "fresh"
                        )
                        if group == category or (
                            category == "fresh" and group in (task, op)
                        ):
                            keep.append(values[task, op, shape]["paired"])
                    means = [
                        statistics.geometric_mean(r[m]["ratio"] for r in keep)
                        for m in METRICS
                    ]
                    print(f"{group:10} {len(keep):2} {means[0]:.5f} {means[1]:.5f}")
            for case, m in sorted(repeated):
                print("both above 1.05", *case, m)
        require(next(source, None) is None, "unexpected trailing data")


def prepare(work):
    require(not work.is_relative_to(Path("src").resolve()), "cannot stage inside src")
    work.mkdir(exist_ok=False, parents=True)
    paths = [Path("Cargo.toml"), Path("Cargo.lock"), Path("crates/bench/runner/src/bin/recurrent.rs")]
    for member in ("crates/envs", "crates/validation", "crates/bench/runner"):
        paths.append(Path(member) / "Cargo.toml")
    for folder in (
        "src",
        "crates/validation/examples",
        "crates/validation/src",
        "crates/envs/src",
    ):
        paths.extend(Path(folder).rglob("*.rs"))
    names = ("control", *VERSIONS)
    for p in paths:
        require(p.resolve() == p.absolute() and not p.is_symlink(), f"linked input {p}")
        dest = work / "frontier" / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    for dst, src, change in (
        ("owned", "frontier", "frontier"),
        ("first", "owned", "repair"),
        ("control", "first", "share"),
    ):
        shutil.copytree(work / src, work / dst)
        args = [
            "patch",
            "--batch",
            "--forward",
            "--fuzz=0",
            "-p1",
            "-i",
            HERE / (change + ".patch"),
        ]
        subprocess.run([*args, "-R"], cwd=work / dst, check=True)
        subprocess.run(args, cwd=work / dst, check=True)
        require(
            all(
                (work / src / p).read_bytes() == (work / dst / p).read_bytes()
                for p in paths
            ),
            f"round trip failed for {change}",
        )
        subprocess.run([*args, "-R"], cwd=work / dst, check=True)
    for name in names:
        shutil.copyfile(HERE / "consumer.rs", work / name / "consumer.rs")


def build(work):
    env = os.environ | {"CARGO_BUILD_JOBS": "4", "CARGO_INCREMENTAL": "0"}
    for k in (
        "RUSTFLAGS",
        "CARGO_ENCODED_RUSTFLAGS",
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
    ):
        env.pop(k, None)
    for name in ("control", *VERSIONS):
        d = work / name
        subprocess.run(
            [
                "cargo",
                "build",
                "--locked",
                "--offline",
                "--release",
                "-p",
                "arbolearn",
                "--lib",
            ],
            cwd=d,
            env=env | {"CARGO_TARGET_DIR": str(d / "target")},
            check=True,
        )
        for layout, flags in LAYOUTS.items():
            subprocess.run(
                [
                    "rustc",
                    "--edition=2024",
                    "-C",
                    "opt-level=3",
                    "-C",
                    "debuginfo=0",
                    *flags,
                    "--extern",
                    "arbolearn=target/release/libarbolearn.rlib",
                    "-L",
                    "dependency=target/release/deps",
                    "consumer.rs",
                    "-o",
                    layout,
                ],
                cwd=d,
                env=env,
                check=True,
            )


def audit(work):
    raw = "".join(command(case, i, True) for i in range(6) for case in CASES).encode()
    first = None
    for name, layout in itertools.product(("control", *VERSIONS), LAYOUTS):
        result = subprocess.run(
            [work / name / layout], input=raw, stdout=subprocess.PIPE, check=True
        ).stdout
        require(len(result.splitlines()) == 6 * len(CASES), "missing reports")
        if first is None:
            first = result
        require(first == result, f"report mismatch in {name} {layout}")
    print("identical reports", len(first), hashlib.sha256(first).hexdigest())


def measure(work, version, layout, i):
    rows = [None] * len(CASES)
    with ExitStack() as stack:
        workers = {}
        for lane in ORDER[i]:
            exe = work / ("control" if lane[0] == "A" else version) / layout
            workers[lane] = stack.enter_context(
                subprocess.Popen(
                    [exe],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
            )
        for j in range(len(CASES)):
            k = (i * 7 + j) % len(CASES)
            samples = {}
            for lane, p in workers.items():
                p.stdin.write(command(CASES[k], i))
                p.stdin.flush()
                pair = json.loads(p.stdout.readline())
                require(len(pair) == 2 and 0 < pair[0] <= pair[1], "invalid quantiles")
                samples[lane] = pair
            rows[k] = [samples[lane] for lane in KEYS]
        for p in workers.values():
            p.stdin.close()
            require(p.wait(timeout=10) == 0, "worker failure")
    return rows


def replay(work):
    build(work)
    audit(work)
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    result = work / "summary.csv"
    with result.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        for version in VERSIONS:
            rows = {layout: [] for layout in LAYOUTS}
            for start in range(0, len(ORDER), 4):
                for layout in list(LAYOUTS) if start % 8 == 0 else reversed(LAYOUTS):
                    for i in range(start, start + 4):
                        rows[layout].append(measure(work, version, layout, i))
            for layout, times in rows.items():
                writer.writerows(summary(version, layout, times))
    analyze(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, metavar="NEW_DIRECTORY")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.replay:
        folder = args.replay.resolve()
        prepare(folder)
        if not args.prepare_only:
            replay(folder)
    elif args.prepare_only:
        parser.error("--prepare-only needs --replay")
    else:
        analyze(DATA)
