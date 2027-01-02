"""Check the published archive or rebuild from the committed stream keys."""

import argparse
import hashlib
import math
from pathlib import Path
from time import perf_counter_ns

from analysis import aggregate, calibrate, decide, signals
from design import HERE, SIZES, TABLES, TASKS, TIMED, digest, manifest, opening, require
from packets import packet

FILES = tuple(
    f"{p}-{t}.{suffix}" for p in SIZES for t in TASKS for suffix in ("txt.gz", "json")
) + ("choices.sha256", "selection_ns.txt")
FREEZE = ("selection", "windows", "calibration")
SOURCES = ("task.rs", "learn.rs", "loss.rs", "oracle.py", "records.py")
LOCAL = (
    "protocol.md",
    "seeds.sha256",
    "development.seeds",
    "screen.seeds",
    "worker.rs",
    "tests.rs",
    "network.rs",
    "design.py",
    "audit.py",
    "packets.py",
    "analysis.py",
    "review.py",
    "test_slope.py",
)


def render(rows):
    def word(v):
        if isinstance(v, float):
            require(math.isfinite(v), "aggregate")
            return f"{v:.12g}"
        return str(v)

    width = len(rows[0])
    require(all(len(r) == width for r in rows), "column count")
    return "".join("\t".join(map(word, r)) + "\n" for r in rows)


def sources():
    paths = [HERE.parent / f for f in SOURCES] + [HERE / f for f in LOCAL]
    root = HERE.parents[5]
    return manifest(root, [p.relative_to(root) for p in paths])


def locked():
    require(sources() == (HERE / "source.sha256").read_text(), "sources")
    rows = (HERE / "lock.tsv").read_text().splitlines()
    require(rows[0] == "utc\tfile\tsha256", "lock header")
    hashes = {f: s for _, f, s in (r.split("\t") for r in rows[1:])}
    require(
        len(rows) == 4 and set(hashes) == {"worker", "source.sha256", "seeds.sha256"},
        "lock",
    )
    for key in ("source.sha256", "seeds.sha256"):
        require(hashes[key] == digest(HERE / key), key)
    return hashes["worker"]


def frozen_times():
    values = {}
    for line in (HERE / "windows.tsv").read_text().splitlines()[1:]:
        task, stop, cap, s, u, a = line.split()
        values[task, int(stop)] = (float(cap), int(s), int(u), int(a))
    return values


def fresh(path, contents):
    with path.open("x") as out:
        out.write(contents)


def compare(write, filename, contents):
    if write:
        fresh(HERE / filename, contents)
    else:
        require((HERE / filename).read_text() == contents, filename)


def review(records, worker=None, write=False, retrained=False):
    expected = locked()
    keys = opening()
    if worker:
        if write:
            require(digest(worker) == expected, "worker")
        require(retrained != write, "choose original or fresh training")
        records.mkdir(exist_ok=False)
    else:
        require(not write, "writing requires fitting")
        require({p.name for p in records.iterdir()} == set(FILES), "record inventory")
        if not retrained:
            compare(False, "records.sha256", manifest(records, FILES))
    tables = {k: [v.split()] for k, v in TABLES.items()}
    original = frozen_times() if retrained else {}
    decisions = {}
    digests = []
    for panel in SIZES:
        for task in TASKS:
            picks, fraction, windows = decisions.get(task, ({}, 1.0, {}))
            extra = [t for schedule in windows.values() for t in schedule.values()]
            rows, checksum = packet(
                panel,
                task,
                keys[panel, task],
                picks,
                fraction,
                extra,
                worker,
                records,
                tables,
            )
            digests.append(checksum)
            signals(panel, task, rows, tables)
            if not picks:
                started = perf_counter_ns()
                decisions[task] = calibrate(task, rows, tables, original)
                duration = perf_counter_ns() - started
                times = records / "selection_ns.txt"
                if worker:
                    with times.open("x" if task == TASKS[0] else "a") as file:
                        print(duration, file=file)
                ns = int(times.read_text().splitlines()[TASKS.index(task)])
                require(ns > 0, "selection duration")
            else:
                aggregate(task, rows, picks, windows, tables)
                ns = 0
            tables["resources"][-1] += (ns,)
        if panel == "development":
            lines = ""
            for name in FREEZE:
                text = render(tables[name])
                compare(write, f"{name}.tsv", text)
                lines += f"{hashlib.sha256(text.encode()).hexdigest()}  {name}.tsv\n"
            path = records / "choices.sha256"
            if worker:
                fresh(path, lines)
            require(path.read_text() == lines, "fixed choices")
    decide(TASKS, tables)
    if worker:
        require({p.name for p in records.iterdir()} == set(FILES), "worker output")
        if write:
            compare(True, "records.sha256", manifest(records, FILES))
    compare(write, "observations.sha256", "".join(digests))
    for key, rows in tables.items():
        if key not in FREEZE and (not retrained or key not in TIMED):
            compare(write, f"{key}.tsv", render(rows))
    return render(tables["screen"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--worker", type=Path)
    parser.add_argument(
        "--write",
        action="store_true",
        help="record the first collection in a new source snapshot",
    )
    parser.add_argument(
        "--retrained",
        action="store_true",
        help="compare a fresh fit at the historical prefix lengths",
    )
    print(review(**vars(parser.parse_args())), end="")
