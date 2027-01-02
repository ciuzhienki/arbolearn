"""Recompute the retained-root readout study, or replay both Rust builds on Linux."""

import argparse
import csv
import itertools
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path("crates/device/bench").resolve()))
from _regression.paired import apply_holm, sign_probability, valid_block
from _timing import p95

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[4] / "docs/performance/regression/retained"
PATCH = HERE / "retained.patch"
READERS = ("owned", "discrete", "sampled")
RULES = ("forward", "visits", "charged", "reverse")
WIDTHS = [2, 17, 65, 257, 97]
METRICS = ("p50", "p95")
CONSUMERS = {"default": [], "cgu1": ["-C", "codegen-units=1"]}
HEADER = ["consumer", "reader", "width", "rule", "metric", "ratios"]
KEYS = ("A", "A2", "B", "B2")
ORDERS = list(itertools.permutations(KEYS))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def commands():
    for reader in READERS:
        for index, width in enumerate(WIDTHS):
            if width == 97 and reader != "discrete":
                continue
            for rule in RULES:
                repeat = max(1, (256 if rule == "reverse" else 1536) // width)
                yield (
                    (reader, str(width), rule),
                    f"{index} {reader} {rule} {repeat}\n",
                    repeat,
                )


def significant(rows, direction):
    tests = {}
    for key, rates in rows.items():
        n = sum(r != 1 for r in rates)
        wins = sum((r - 1) * direction > 0 for r in rates)
        test = {"p": sign_probability(wins, n) if n else 1.0}
        tests[key] = {"paired": {key[-1]: test}}
    apply_holm(tests)
    return {key for key, row in tests.items() if row["paired"][key[-1]]["regression"]}


def analyze(path):
    panels = {name: {} for name in CONSUMERS}
    expected = {(*key, m) for key, _, _ in commands() for m in METRICS}
    with path.open(newline="") as stream:
        rows = csv.reader(stream)
        require(next(rows, None) == HEADER, "invalid CSV header")
        for name, reader, width, rule, metric, values in rows:
            key = (reader, width, rule, metric)
            require(
                name in panels and key not in panels[name],
                f"unknown or repeated row {name} {key}",
            )
            rates = list(map(float, values.split()))
            require(
                len(rates) == len(ORDERS) and all(0 < v < math.inf for v in rates),
                f"invalid ratios {key}",
            )
            panels[name][key] = rates
    results = {}
    for name, rows in panels.items():
        require(rows.keys() == expected, f"incorrect case matrix for {name}")
        ratios = {k: statistics.median(v) for k, v in rows.items()}
        faster, slower = (significant(rows, d) for d in (-1, 1))
        results[name] = (faster, slower)
        print(f"{name}  faster {len(faster)}  slower {len(slower)}  of {len(rows)}")
        for group in ("all", *READERS, *RULES):
            means = [
                statistics.geometric_mean(
                    v
                    for k, v in ratios.items()
                    if k[-1] == m and (group == "all" or group in k)
                )
                for m in METRICS
            ]
            print(f"  {group:9} {means[0]:.6f} {means[1]:.6f}")
        for k in sorted(slower):
            print(f"  slower {'/'.join(k)} {ratios[k]:.6f}")
    for label, pair in zip(("faster", "slower"), zip(*results.values()), strict=True):
        print(f"both {label} {len(set.intersection(*pair))}")


def stage(work):
    paths = [
        Path(p)
        for p in (
            "Cargo.toml",
            "Cargo.lock",
            "crates/bench/runner/Cargo.toml",
            "crates/bench/runner/src/bin/recurrent.rs",
            "crates/envs/Cargo.toml",
            "crates/validation/Cargo.toml",
        )
    ]
    for path in map(
        Path,
        (
            "src",
            "crates/envs/src",
            "crates/validation/src",
            "crates/validation/examples",
        ),
    ):
        require(not work.is_relative_to(path.resolve()), "work must be outside sources")
        paths.extend(path.rglob("*.rs"))
    work.mkdir(parents=True, exist_ok=False)
    a, b = work / "A", work / "B"
    for path in paths:
        require(
            not path.is_symlink() and path.resolve() == path.absolute(),
            f"linked input {path}",
        )
        (a / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, a / path)
    # Disable GNU patch's automatic reversal even for the explicit -R pass.
    args = ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", PATCH]
    subprocess.run([*args, "-R"], cwd=a, check=True)
    shutil.copytree(a, b)
    subprocess.run(args, cwd=b, check=True)
    changed = {
        Path(s[6:]) for s in PATCH.read_text().splitlines() if s.startswith("--- a/")
    }
    require(
        len(changed) == 7 and all(p.is_relative_to("src/root") for p in changed),
        "unexpected patch",
    )
    require(
        {p for p in paths if (a / p).read_bytes() != p.read_bytes()} == changed,
        "wrong control",
    )
    require(
        all((b / p).read_bytes() == p.read_bytes() for p in paths), "failed round trip"
    )


def cargo(folder, env, action, *args):
    subprocess.run(
        ["cargo", action, "--locked", "--offline", "--lib", "-p", "arbolearn", *args],
        cwd=folder,
        env=env | {"CARGO_TARGET_DIR": str(folder / "target")},
        check=True,
    )


def build(folder, name, env):
    cargo(folder, env, "build", "--release")
    release = folder / "target/release"
    exe = folder / name
    shutil.copyfile(HERE / "bench.rs", folder / "bench.rs")
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-C",
            "opt-level=3",
            "-C",
            "debuginfo=0",
            *CONSUMERS[name],
            "--extern",
            # The archived bench.rs uses the original crate name.
            f"mcts={release}/libarbolearn.rlib",
            "-L",
            f"dependency={release}/deps",
            folder / "bench.rs",
            "-o",
            exe,
        ],
        cwd=folder,
        env=env,
        check=True,
    )
    return exe


def measure(binaries):
    cases = list(commands())
    ratios = {(*key, m): [] for key, _, _ in cases for m in METRICS}
    for i in range(len(ORDERS)):
        order = ORDERS[(5 * i + 11) % len(ORDERS)]
        with ExitStack() as stack:
            workers = {}
            for lane in order:
                proc = stack.enter_context(
                    subprocess.Popen(
                        [binaries[lane[0]]],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                        bufsize=1,
                    )
                )
                require(
                    json.loads(proc.stdout.readline()) == WIDTHS, "wrong fixture widths"
                )
                workers[lane] = proc
            start = i * 7 % len(cases)
            for key, command, repeat in cases[start:] + cases[:start]:
                samples = {}
                for lane, proc in workers.items():
                    proc.stdin.write(command)
                    proc.stdin.flush()
                    values = json.loads(proc.stdout.readline())
                    require(valid_block(values, 31), "invalid timing block")
                    samples[lane] = (
                        statistics.median(values) / repeat,
                        p95(values) / repeat,
                    )
                for j, metric in enumerate(METRICS):
                    a, a2, b, b2 = (samples[k][j] for k in KEYS)
                    ratios[(*key, metric)].append(math.sqrt(b / a * b2 / a2))
            for proc in workers.values():
                proc.stdin.close()
                require(proc.wait(timeout=20) == 0, "worker failure")
    return ratios


def compare(work, env):
    for lane in "AB":
        folder = work / lane
        with (folder / "src/search/_root_probe.rs").open("xb") as file:
            file.write((HERE / "probe.rs").read_bytes())
        with (folder / "src/search.rs").open("a") as file:
            file.write("\n#[cfg(test)]\nmod _root_probe;\n")
        filters = (
            ["--exact", "search::_root_probe::compare_roots"]
            if lane == "A"
            else ["root::", "sampled::", "search::"]
        )
        cargo(
            folder,
            env | {"ROOT_PROBE": str(folder / "records")},
            "test",
            "--",
            "--test-threads=2",
            "--color=never",
            *filters,
        )
    a, b = (work / lane / "records.bits" for lane in "AB")
    require(
        a.read_bytes() == b.read_bytes() and a.stat().st_size,
        "readout mismatch or empty outputs",
    )
    lines = (p.with_suffix(".alloc").read_text().splitlines() for p in (a, b))
    totals = [0] * 4
    count = 0
    for left, right in zip(*lines, strict=True):
        ta, na, ca, ba = left.split()
        tb, nb, cb, bb = right.split()
        values = list(map(int, (ca, ba, cb, bb)))
        require(
            (ta, na) == (tb, nb)
            and 0 <= values[2] <= values[0]
            and 0 <= values[3] <= values[1],
            f"allocation mismatch {left} / {right}",
        )
        totals = [x + y for x, y in zip(totals, values, strict=True)]
        count += 1
    require(count == 4860, "wrong scenario count")
    print("identical", count, a.stat().st_size, sha256(a.read_bytes()).hexdigest())
    print("requests and bytes A B", totals)


def replay(work, cpu):
    allowed = os.sched_getaffinity(0)
    cpu = min(allowed) if cpu is None else cpu
    require(cpu in allowed, "CPU outside allowed affinity")
    env = os.environ | {
        "CARGO_BUILD_JOBS": "2",
        "CARGO_INCREMENTAL": "0",
        "CARGO_PROFILE_DEV_DEBUG": "0",
        "CARGO_PROFILE_TEST_DEBUG": "0",
    }
    for feature in (None, "search", "rl"):
        args = ["--no-default-features", "--features", feature] if feature else []
        cargo(work / "B", env, "clippy", "--no-deps", *args, "--", "-D", "warnings")
    with (work / "pairs.csv").open("x", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEADER)
        for name in CONSUMERS:
            bins = {lane: build(work / lane, name, env) for lane in "AB"}
            try:
                os.sched_setaffinity(0, {cpu})
                rows = measure(bins)
            finally:
                os.sched_setaffinity(0, allowed)
            for key, rates in sorted(rows.items()):
                writer.writerow((name, *key, " ".join(f"{v:.10g}" for v in rates)))
    analyze(work / "pairs.csv")
    compare(work, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="new work directory")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="stage and verify the two trees without compiling",
    )
    parser.add_argument("--cpu", type=int, help="logical CPU for timed workers")
    args = parser.parse_args()
    files = [HERE / "probe.rs", HERE / "bench.rs", PATCH, DATA / "pairs.csv"]
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in files}
    require(
        hashes == json.loads((DATA / "evidence.json").read_text())["sha256"],
        "archive checksum mismatch",
    )
    if args.replay:
        work = args.replay.resolve()
        stage(work)
        if not args.prepare_only:
            replay(work, args.cpu)
    elif args.prepare_only or args.cpu is not None:
        parser.error("--prepare-only and --cpu need --replay")
    else:
        analyze(DATA / "pairs.csv")


if __name__ == "__main__":
    main()
