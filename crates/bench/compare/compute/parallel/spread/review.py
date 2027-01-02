"""Recompute archived measurements on CPU or check equality with a second device run."""

import argparse
import csv
import math
from datetime import datetime
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from statistics import mean, median

import ledger
import scores
from audit.recompute import audit
from audit.repeat import audit as repeat_audit
from record import SECTIONS
from resolution import results as follow
from slate import GUARDS, HERE, require, secrets, verify


def telemetry(root, times):
    rows = []
    for name in times:
        folder = root / name
        cpu = [
            list(map(int, line.split()))
            for line in (folder / "cpu.tsv").read_text().splitlines()
        ]
        require(
            len(cpu) >= 2 and all(len(c) == len(cpu[0]) >= 4 for c in cpu),
            "missing CPU samples",
        )
        for a, b in pairwise(cpu):
            require(a[0] < b[0] and 0 <= b[2] - a[2] <= b[1] - a[1], "bad CPU counters")
        busy = 1 - (cpu[-1][2] - cpu[0][2]) / (cpu[-1][1] - cpu[0][1])
        with (folder / "gpu.csv").open() as f:
            gpu = list(csv.reader(f, skipinitialspace=True))
        require(
            len(gpu) >= 2 and all(len(row) == 7 for row in gpu), "missing GPU samples"
        )
        stamps = [datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f") for r in gpu]
        require(stamps == sorted(stamps), "GPU clock moved backwards")
        elapsed = sum(times[name]) / 1e9
        require(
            min(
                (stamps[-1] - stamps[0]).total_seconds(), (cpu[-1][0] - cpu[0][0]) / 1e9
            )
            > 0.80 * elapsed,
            "incomplete sampling period",
        )
        util, mhz, celsius, power, memory = [
            [float(row[i]) for row in gpu] for i in range(2, 7)
        ]
        require(
            all(0 <= x <= 100 for x in util)
            and all(
                math.isfinite(x) and x >= 0
                for series in (mhz, celsius, power, memory)
                for x in series
            ),
            "invalid telemetry",
        )
        rows.append(
            [
                name,
                elapsed,
                100 * busy,
                len(gpu),
                mean(util),
                median(util),
                max(util),
                median(mhz),
                max(celsius),
                mean(power),
                max(memory),
            ]
        )
    return scores.table(
        "section seconds cpu_pct gpu_samples mean_pct median_pct peak_pct median_mhz peak_c mean_w max_mib",
        rows,
    )


def compared(data):
    rows = []
    for task in ledger.CALLS:
        jobs = [j[task] for j in data.values() if task in j]
        by_arm = [s for group in jobs for lst in group.values() for s in lst]
        rows.append(
            [
                task,
                len(jobs),
                len(by_arm),
                sum(s.words for s in by_arm),
                sum(s.calls for s in by_arm),
                max(s.retained for s in by_arm),
            ]
        )
    return scores.table(
        "task cases runs recorded_words traversal_launches max_tree_bytes", rows
    )


def select(root, key_file):
    verify()
    keys = secrets(key_file, early=True)
    c, mc, _ = ledger.load_section(root, "check", keys)
    v, mv, _ = ledger.load_section(root, "validation", keys)
    require(mc == mv and c, "changed setup")
    result = scores.validation_table(v)[1]
    print(result, end="")
    return result


def panels(root, results):
    selected, validation = scores.validation_table(results["validation"])
    text, decisions = scores.decision(results, selected)
    audit(root, text)
    return {
        "validation": validation,
        "decisions": text,
        "workloads": scores.workloads(results, selected),
        "checks": compared(results["check"]),
    }, decisions


def decision(data, rows, gates):
    passed = scores.accepted(rows)
    unaffected = all(
        scores.upper(data[s], c, "play") < Fraction(11, 10)
        for s in ("a", "b")
        for c in GUARDS
        if c != "Short"
    )
    main = all(
        r[6] <= 0.05 and 0.95 <= r[12] <= 1 / 0.95 and r[15] <= 1
        for r in rows
        if r[1] == "play"
    )
    resident = (
        all(t in passed for t in ("labels", "value", "rank", "fresh")) and gates["read"]
    )
    full = resident and unaffected and main and all(gates.values())
    print("first decision", passed)
    print("follow-up", gates)
    print("timing evidence for resident passes", resident, "for static traversal", full)
    return resident, full


def report(root, output, key_file, *, check):
    verify()
    data, machine, durations = ledger.load(root, secrets(key_file))
    files, rows = panels(root, data)
    files["startup"] = scores.cold_table(data["first"])
    files["machine"] = telemetry(root, durations)
    print(machine["device"], machine["compiler"], machine["driver"])
    extra, gates, period, second = follow.analyze(root)
    require(
        all(second[k] == v for k, v in machine.items() if k != "driver"),
        "different machine",
    )
    duplicates = repeat_audit(root, extra["follow"])
    require(
        gates["timers"]
        == all(x < Fraction(11, 10) for pair in duplicates.values() for x in pair),
        "independent timer control differs",
    )
    files.update(extra)
    files["recheck"] = telemetry(root, period)
    decision(data, rows, gates)
    if not check:
        output.mkdir(parents=True)
    for name, content in files.items():
        path = output / f"{name}.tsv"
        if check:
            require(path.read_text() == content, f"changed {name} table")
        else:
            with path.open("x") as out:
                out.write(content)
    print(len(files), "tables checked" if check else "tables written")


def compare(root, second, key_file):
    verify()
    keys = secrets(key_file)
    follow.compare(root, second)
    for section in SECTIONS:
        before, _, _ = ledger.load_section(root, section, keys)
        after, _, _ = ledger.load_section(second, section, keys)
        require(
            ledger.stable(before) == ledger.stable(after), f"different replay {section}"
        )
        print(section, len(before), "jobs matched apart from timing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_mutually_exclusive_group(required=True)
    operations.add_argument("--check", action="store_true")
    operations.add_argument("--write", type=Path)
    operations.add_argument("--select", action="store_true")
    operations.add_argument("--compare", type=Path)
    parser.add_argument("--records", type=Path, default=HERE / "records")
    parser.add_argument("--keys", type=Path, default=HERE / "reveal.txt")
    args = parser.parse_args()
    if args.select:
        select(args.records, args.keys)
    elif args.compare:
        compare(args.records, args.compare, args.keys)
    else:
        report(args.records, args.write or HERE / "tables", args.keys, check=args.check)
