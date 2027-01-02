"""Record format, input checks, and frozen controls for the CPU replication."""

import hashlib
import json
import lzma
import math
import statistics as st
import struct
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = {"cliff": 148, "lake": 44, "inventory": 55}
BUDGETS = (768, 1536)
LOSSES = ("huber", "centered", "ranking")
PANELS = {"development": 96, "validation": 96, "a": 192, "b": 192}
FIXED = ("uniform", "ema8", "ema4", "ema2", "swa2", "swa3", "swa5", "swa7")
ADAPTIVE = ("stable", "confidence")
EXCHANGED = ("exchange_stable", "exchange_confidence")
TABLES = ("fixed_stable", "fixed_confidence")
RULES = FIXED + ADAPTIVE + ("neutral", "surprise") + EXCHANGED
HISTORICAL = {"cliff": 1152, "lake": 1408, "inventory": 512}
BINARY = struct.Struct("<Q")
REAL = struct.Struct("<d")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    require(
        path.is_file() and not path.is_symlink(), f"missing regular file {path.name}"
    )
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(folder, names):
    return "".join(f"{digest(folder / name)}  {name}\n" for name in names)


def verify(path, folder):
    entries = path.read_text().splitlines()
    require(entries, f"empty manifest {path.name}")
    for row in entries:
        expected, name = row.split("  ")
        require(digest(folder / name) == expected, f"changed {name}")


def seeds(path):
    require(
        (HERE / "commitment.sha256").read_text() == f"{digest(path)}  seeds.tsv\n",
        "incorrect seed reveal",
    )
    result = {}
    bases = set()
    for (panel, n), line in zip(
        PANELS.items(), path.read_text().splitlines(), strict=True
    ):
        label, left, right, count = line.split("\t")
        require(label == panel and int(count) == n, "unexpected panel")
        for base in (int(left), int(right)):
            require(base in range(10**14, 9 * 10**14, 10_000), "base out of range")
            require(base not in bases, "overlapping seed blocks")
            bases.add(base)
        result[panel] = (int(left), int(right))
    return result


def dates(end):
    return tuple(range(end // 3, end + 1, end // 12))


def checkpoints(end):
    return dates(end) + tuple(t for t in range(64, 769, 64) if t not in dates(end))


def identity(row, task, replay, initial):
    require(
        set(row) == {"inputs", "trials"} and set(row["trials"]) == set(LOSSES),
        "task shape",
    )
    for info, side in zip(row["inputs"], range(2), strict=True):
        spec = {
            "task": task,
            "seed": replay + side,
            "batch": TASKS[task],
            "engine": "schedule",
            "method": "double",
            "boundary": "fit",
            "inference": "resident",
            "hidden": 127,
            "rate": 0.004,
            "gamma": 0.95,
            "steps": 1536,
            "sync": 28,
        }
        require(
            info["spec"] == spec and info["initial"] == initial + side,
            "wrong trajectory",
        )


def cases(folder, panel, bases):
    first, second = bases[panel]
    with lzma.open(folder / f"{panel}.jsonl.xz") as stream:
        for i in range(1, PANELS[panel] + 1, 2):
            for task in TASKS:
                line = stream.readline()
                require(line.endswith(b"\n"), f"missing {panel} pair {i} for {task}")
                record = json.loads(line)
                identity(record, task, first + i, second + i)
                yield task, record
        require(not stream.read(1), f"extra {panel} records")


def coefficients(trace):
    """Convert incoming and retained masses into final linear coefficients."""
    require(len(trace) == 9, "incorrect read count")
    result = []
    for incoming, mass in trace:
        require(0 <= incoming <= mass <= 9, "invalid averaging mass")
        fraction = incoming / mass if mass > 0 else 0.0
        result = [value * (1 - fraction) for value in result] + [fraction]
    require(abs(sum(result) - 1) < 1e-12, "coefficient sum")
    return result


def choices(score, end):
    singles = [str(t) for t in sorted(checkpoints(end), reverse=True)]
    candidates = singles + list(FIXED)
    require(set(score) == set(candidates), "incomplete choice set")
    return {
        "checkpoint": sorted(singles, key=score.get, reverse=True)[:2],
        "fixed": sorted(candidates, key=score.get, reverse=True)[:2],
    }


def scope(task, loss, end):
    return f"{task}.{loss}.{end}"


def calibration(folder, panel, bases):
    results = defaultdict(lambda: defaultdict(list))
    schedules = defaultdict(lambda: defaultdict(list))
    for task, row in cases(folder, panel, bases):
        for loss in LOSSES:
            for _, side in zip(range(2), row["trials"][loss], strict=True):
                for end, window in zip(BUDGETS, side, strict=True):
                    key = scope(task, loss, end)
                    require(window["end"] == end, "budget")
                    for step, frame in zip(
                        checkpoints(end), window["checkpoints"], strict=True
                    ):
                        require(
                            frame["step"] == step and frame["age"] == step % 28, "step"
                        )
                        results[key][str(step)].append(frame["quality"]["mean"])
                    for name in FIXED:
                        results[key][name].append(
                            window["averages"][name]["quality"]["mean"]
                        )
                    for name in ADAPTIVE:
                        trace = window["averages"][name]["trace"]
                        schedules[key][name].append(coefficients(trace))

    means, tables = {}, {}
    for key, group in results.items():
        means[key] = {name: st.fmean(values) for name, values in group.items()}
        for values in group.values():
            require(
                len(values) == PANELS[panel] and all(map(math.isfinite, values)),
                "development scores",
            )
        tables[key] = [
            [st.fmean(v) for v in zip(*schedules[key][name], strict=True)]
            for name in ADAPTIVE
        ]
    return means, tables


def development(folder, bases):
    group, tables = calibration(folder, "development", bases)
    finalists = {
        key: choices(scores, int(key.split(".")[-1])) for key, scores in group.items()
    }
    return {"tables": tables, "finalists": finalists, "means": group}


def validation(folder, bases, plan):
    group, _ = calibration(folder, "validation", bases)
    winners = {}
    for key, shortlists in plan["finalists"].items():
        winners[key] = {}
        for kind, names in shortlists.items():
            scores = group[key]
            winners[key][kind] = max(names, key=lambda x: (scores[x], preference(x)))
    return {"winners": winners, "means": group}


def preference(name):
    return int(name) if name.isdecimal() else -FIXED.index(name)


def packed(table):
    """Preserve the exact development coefficients across JSON readers."""
    return {
        key: [[BINARY.unpack(REAL.pack(x))[0] for x in weights] for weights in pair]
        for key, pair in table.items()
    }


def canonical(value):
    return (
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()
