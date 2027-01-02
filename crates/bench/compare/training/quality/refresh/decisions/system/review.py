"""Verify both CPU timing studies and report paired timing ratios."""

import csv
import math
import statistics as st
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("reference", "rebuild", "reuse", "resume")
TASKS = ("cliff", "lake", "inventory")
SIZES = (1, 2, 4)
TRIALS = range(1, 13)


def load(arch):
    rows = {}
    losses = {}
    setup = {}
    with (HERE / f"{arch}.csv").open() as src:
        for label, task, index, arm, prepare, elapsed, steps, bits in csv.reader(src):
            key = task, int(index)
            if label != "reuse" or steps != "1024" or arm not in ARMS:
                raise ValueError("unexpected measurement")
            if (
                int(prepare) <= 0
                or int(elapsed) <= 0
                or setup.setdefault(task, int(prepare)) != int(prepare)
            ):
                raise ValueError("setup or timing")
            value = struct.unpack("<f", struct.pack("<I", int(bits)))[0]
            if not (math.isfinite(value) and value >= 0) or bits != losses.setdefault(
                key, bits
            ):
                raise ValueError("different final losses")
            timings = rows.setdefault(key, {})
            if arm in timings:
                raise ValueError("duplicate")
            timings[arm] = int(elapsed)
    if set(rows) != {(task, n) for task in TASKS for n in TRIALS}:
        raise ValueError("incomplete study")
    for (_, index), timings in rows.items():
        i = index % len(ARMS)
        if tuple(timings) != ARMS[i:] + ARMS[:i]:
            raise ValueError("path order")
    return rows, losses, setup


def setup_order():
    for task in TASKS:
        for trial in TRIALS:
            i = trial % len(SIZES)
            for position, size in enumerate(SIZES[i:] + SIZES[:i]):
                paths = ("rebuild", "reuse")
                if (trial + position) % 2:
                    paths = paths[::-1]
                for arm in paths:
                    yield task, trial, size, arm


def check_setup(records, losses):
    groups = {}
    for record, (task, trial, size, arm) in zip(records, setup_order(), strict=True):
        if record[:5] != ["setup", task, str(trial), str(size), arm]:
            raise ValueError("unexpected group or path order")
        prepare, total, steps = map(int, record[5:8])
        if steps != 1024 or not 0 < prepare < total:
            raise ValueError("invalid preparation, total or fit length")
        expected = [
            losses[task, (trial - 1 + i) % len(TRIALS) + 1] for i in range(size)
        ]
        if record[8:] != expected:
            raise ValueError("unexpected final loss bits for group")
        timings = groups.setdefault((task, size, trial), {})
        timings[arm] = total
        timings[f"{arm}_setup"] = prepare
    return groups


def report(arch, task, size, trials, setup=None):
    def milliseconds(key):
        if key not in trials[0]:
            return ""
        return f"{st.median(row[key] for row in trials) / 1e6:.5f}"

    def ratio(a, b):
        if a not in trials[0] or b not in trials[0]:
            return ""
        return f"{st.median(row[a] / row[b] for row in trials):.5f}"

    print(
        arch,
        task,
        "prepared" if setup is not None else "inclusive",
        size,
        len(trials),
        f"{setup / 1e6:.5f}" if setup is not None else "",
        *(milliseconds(a) for a in ARMS),
        ratio("rebuild", "reuse"),
        ratio("resume", "reuse"),
        ratio("reuse", "reference"),
        milliseconds("rebuild_setup"),
        milliseconds("reuse_setup"),
        sum(row["reuse"] < row["rebuild"] for row in trials),
        sep="\t",
    )


def main():
    print(
        "cpu",
        "task",
        "panel",
        "fits",
        "pairs",
        "setup_once_ms",
        *(f"{a}_ms" for a in ARMS),
        "speedup",
        "resume_ratio",
        "cursor_ratio",
        "rebuild_setup_ms",
        "reuse_setup_ms",
        "reuse_wins",
        sep="\t",
    )
    reference = None
    for arch in ("x86_64", "aarch64"):
        rows, losses, setup = load(arch)
        if reference is not None and reference != losses:
            raise ValueError("different final loss bits across architectures")
        reference = losses
        with (HERE / f"setup-{arch}.csv").open() as src:
            groups = check_setup(csv.reader(src), losses)
        for task in TASKS:
            report(arch, task, 1, [rows[task, n] for n in TRIALS], setup[task])
            for size in SIZES:
                report(arch, task, size, [groups[task, size, n] for n in TRIALS])


if __name__ == "__main__":
    main()
