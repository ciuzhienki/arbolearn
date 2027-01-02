"""Common model controls and disjoint seed blocks for paired training."""

import json
import lzma
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUPPORT = HERE.parent / "support"
sys.path.insert(0, str(SUPPORT))

import cohort as c
from records import digest, manifest, require, verify

STEADY = c.CALIBRATION.copy()
LATE = {"late_" + k: n for k, n in STEADY.items()}
CAL = STEADY | LATE
BLIND = c.BLIND | {"late_" + k: n for k, n in c.BLIND.items()}
PANELS = CAL | BLIND
ARMS = ("all", "prefix")
SETTINGS = ("steady", "transfer", "local")
READS = tuple(c.DATES)
WARM = 512
BLOCKS = 16
CALLS = 4096


def source():
    verify(HERE / "source.sha256", HERE)
    verify(HERE / "rust.sha256", c.ROOT)
    return digest(HERE / "source.sha256")


def seeds(path):
    require(
        (HERE / "commitment.sha256").read_text() == f"{digest(path)}  seeds.tsv\n",
        "wrong commitment",
    )
    prior = {v for pair in c.seeds(SUPPORT / "seeds.tsv").values() for v in pair}
    for old in (c.STREAM, c.STREAM / "choice", c.STREAM / "guard"):
        for line in (old / "seeds.tsv").read_text().splitlines():
            prior.update(map(int, line.split()[1:3]))
    result = {}
    for line, (label, n) in zip(
        path.read_text().splitlines(), (STEADY | BLIND).items(), strict=True
    ):
        name, replay, initial, count = line.split("\t")
        require(label == name and int(count) == n, "wrong panel")
        pair = int(replay), int(initial)
        for item in pair:
            require(
                item in range(10**14, 9 * 10**14, 10_000) and item not in prior,
                "seed overlap",
            )
            prior.add(item)
        result[name] = pair
        if name in STEADY:
            result["late_" + name] = tuple(x + 5 * c.UNIT for x in pair)
    streams = set()
    for name, n in PANELS.items():
        replay, initial = result[name]
        for i in range(1, n + 1):
            for task in c.TASKS:
                r, m = c.shifted(task, replay + i, initial + i)
                for value in (r, m, *(r + j * c.UNIT for j in range(1, 4))):
                    require(
                        0 < value < 2**64 and value not in streams,
                        "seed stream collision",
                    )
                    streams.add(value)
    return result


def identity(task, row, pair, late):
    require(
        set(row) == {"info", "late", "all_first", "arms", "plans", "proof"},
        "model fields",
    )
    require(
        row["late"] is late and row["all_first"] is (pair[0] % 2 == 0),
        "logger or fit order",
    )
    require(
        len(row["proof"]) == 64 and len(bytes.fromhex(row["proof"])) == 32,
        "trace checksum",
    )
    require(
        len(row["plans"]) == len(c.BUDGETS) and len(row["arms"]) == 2,
        "wrong dimensions",
    )
    for arm in row["arms"]:
        require(set(arm) == {"reads", "windows"}, "unexpected model output")
        c.identity({"info": row["info"], **arm}, task, *pair)


def records(folder, panel, bases):
    with lzma.open(folder / f"{panel}.jsonl.xz") as file:
        for index in range(1, PANELS[panel] + 1):
            line = file.readline()
            require(line.endswith(b"\n"), "incomplete record")
            data = json.loads(line)
            for task, item in zip(c.TASKS, data, strict=True):
                identity(
                    task,
                    item,
                    tuple(v + index for v in bases[panel]),
                    panel.startswith("late_"),
                )
            yield data
        require(not file.read(1), "additional records")


def files(panels):
    return sorted(f"{k}.{s}" for k in panels for s in ("json", "jsonl.xz"))


def inventory(folder, panels):
    require(folder.is_dir() and not folder.is_symlink(), "missing menu records")
    require(
        sorted(f.name for f in folder.iterdir()) == files(panels),
        "missing or extra panels",
    )
    return manifest(folder, files(panels))
