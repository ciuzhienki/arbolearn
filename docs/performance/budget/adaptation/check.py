"""Check budget --adaptive output against the snapshots and published tables."""

import argparse
import math
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PATCH = ROOT / "bench/compare/sampled/incremental-adaptation.patch"
PLAN = Path("src/sampled/_tree/_plan.rs")
FILES = [
    Path(f"examples/budget/regressions/{name}.txt") for name in ("adaptive", "online")
]
TASKS = {"Lake": "FrozenLake", "Cliff": "CliffWalking", "Contracts": "Contracts"}
STARTS = (570000, 580000, 590000, 600000)


def archive(folder):
    return b"".join((folder / path).read_bytes() for path in FILES)


def history():
    # Rebuild the incremental snapshots and test the reverse patch in isolation.
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        for path in (PLAN, *FILES):
            (folder / path).parent.mkdir(parents=True, exist_ok=True)
            (folder / path).write_bytes((ROOT / path).read_bytes())
        for direction in ("--forward", "--reverse"):
            result = subprocess.run(
                ["patch", "-p1", "--batch", "--fuzz=0", direction],
                cwd=folder,
                input=PATCH.read_bytes(),
                capture_output=True,
                check=True,
            )
            assert b"offset" not in result.stdout
            if direction == "--forward":
                old = archive(folder)
        assert archive(folder) == archive(ROOT)
        assert (folder / PLAN).read_bytes() == (ROOT / PLAN).read_bytes()
        return old


def table(task, start, data):
    panel = "ABCD"[STARTS.index(start)]
    values = [TASKS[task] + " " + panel]
    online = panel in "CD"
    source = "online regret " if online else "uct regret "
    values.append(f"{data[source + 'fixed'][0]:.5f}")
    keys = ("local", "stream", "vs-local") if online else ("uct-local", "uct-pooled")
    for key in keys:
        delta, se = data["delta " + key]
        new = "stream" if key == "vs-local" else key.removeprefix("uct-")
        old = "local" if key == "vs-local" else "fixed"
        # All three displayed means are independently rounded to seven places.
        assert abs(data[source + new][0] - data[source + old][0] - delta) <= 1.51e-7
        values.append(f"{delta:+.5f} ± {se:.5f}".replace("-", "−"))
    if not online:
        counts = [round(256 * data["uct change " + k][0]) for k in ("small", "large")]
        values.append(", ".join(map(str, counts)))
    return "| " + " | ".join(values) + " |"


def audit(report, failures, expected):
    assert failures.read_bytes() == expected
    losses = Counter()
    roots = [set(), set()]
    for line in expected.decode().splitlines():
        task, seed, *fields = line.split()
        start = int(seed) // 10000 * 10000
        online = start >= 590000
        for field in fields:
            key, text = field.split(":") if online else (seed, field)
            roots[online].add((task, key))
            for item in text.split(","):
                losses[task, start, item.split("=")[0]] += 1
    print("affected roots", *(len(xs) for xs in roots))
    lines = iter(report.read_text().splitlines())
    outputs = {}
    for online, starts in ((False, STARTS[:2]), (True, STARTS[2:])):
        for task in TASKS:
            for start in starts:
                header = next(lines)
                label = (
                    f"online {task} {start} "
                    if online
                    else f"{task} {start}..{start + 256} "
                )
                assert header.startswith(label)
                data = {}
                for _ in range(13 if online else 59):
                    metric, mean, se = re.fullmatch(
                        r"(.+?) +(-?[0-9.]+) +se +([0-9.]+)", next(lines)
                    ).groups()
                    assert metric not in data
                    data[metric] = float(mean), float(se)
                    assert all(map(math.isfinite, data[metric]))
                    kind, name = metric.split(" ", 1)
                    n = 1024 if online else 256
                    if kind == "lost":
                        assert round(n * float(mean)) == losses.pop(
                            (task, start, name), 0
                        )
                    elif kind == "coverage" or (kind == "covers" and name != "mask"):
                        assert round(n * (1 - float(mean))) == losses.pop(
                            (task, start, name + "-miss"), 0
                        )
                print(table(task, start, data))
                outputs[task, start] = header, data
    assert next(lines, None) is None and not losses
    return outputs


def changes(snapshot):
    rows = [{}, {}]
    for line in snapshot.decode().splitlines():
        task, seed, details = line.split(maxsplit=2)
        rows[int(seed) >= 590000][task, seed] = details
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("failures", type=Path)
    parser.add_argument(
        "--incremental", type=Path, nargs=2, metavar=("REPORT", "FAILURES")
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("checks require Python without -O")
    snapshot = archive(ROOT)
    current = audit(args.report, args.failures, snapshot)
    text = Path(__file__).resolve().parents[1].joinpath("adaptation.md").read_text()
    for key, (_, data) in current.items():
        assert table(*key, data) in text, key
    if args.incremental:
        historical = history()
        old = audit(*args.incremental, historical)
        for before, after in zip(changes(historical), changes(snapshot), strict=True):
            removed = len(before.keys() - after.keys())
            added = len(after.keys() - before.keys())
            edited = sum(before[k] != after[k] for k in before.keys() & after.keys())
            assert (
                f"| {len(before)} | {len(after)} | {removed} | {added} | {edited} |"
                in text
            )
        for key, (header, data) in current.items():
            other, previous = old[key]
            assert header == other and data.keys() == previous.keys()
            for name, value in data.items():
                if value != previous[name]:
                    assert key[0] != "Cliff"
                    assert name.startswith(
                        (
                            "uct regret ",
                            "uct task ",
                            "online regret ",
                            "lost ",
                            "won ",
                            "delta ",
                        )
                    )
                    assert name.split(" ")[-1] not in ("full", "mask", "trust")


if __name__ == "__main__":
    main()
