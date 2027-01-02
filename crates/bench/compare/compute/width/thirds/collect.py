"""Run each frozen panel once, with an external stop between tuning and final runs."""

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
PROJECT = "crates/bench/compare/compute/width/thirds/"
WIDTHS = {"stock": 576, "dispatch": 144, "spike": 256, "dense": 256}
BUDGETS = (64, 512)
SIZE = {"development": 64, "validation": 64, "a": 128, "b": 128}
METHODS = (
    "T16",
    "Drawn",
    "Adaptive",
    "Matched",
    "Resume",
    "Tuned",
    "B3",
    "ASH",
    "Cycle",
)
ROLES = ("law", "draws", "permutation", "search", "order")
SEEDS = json.loads((HERE / "seeds.json").read_text(encoding="utf-8"))
SELECTION = "panel\tfamily\tbudget\tcap\tn\tmean\trank\tretained\n"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def seal(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return seal(path.read_bytes())


def verify_sources(root=None):
    for line in (HERE / "source.sha256").read_text().splitlines():
        expected, name = line.split("  ")
        if name.startswith(PROJECT):
            path = HERE / name.removeprefix(PROJECT)
        elif root is None:
            continue
        else:
            path = Path(root) / name
        require(digest(path) == expected, f"changed source {name}")


def grid(task, b):
    return sorted(
        {
            min(k, WIDTHS[task], b)
            for k in (4, 8, 16, 32, 64, 128, 256, WIDTHS[task], 16 if b == 64 else 73)
        }
    )


def streams(panel, task, i):
    for role in ROLES:
        key = f"thirds:{SEEDS[panel]}:{task}:{i}:{role}"
        yield int(seal(key.encode())[:16], 16)


def stream_check():
    require(set(SEEDS) == set(SIZE), "panels")
    keys = [
        x
        for p, n in SIZE.items()
        for task in WIDTHS
        for i in range(n)
        for x in streams(p, task, i)
    ]
    require(len(set(keys)) == len(keys), "duplicate seed")


def jobs(panel, caps):
    for task in WIDTHS:
        sets = [caps[task, b] for b in BUDGETS]
        final = panel in ("a", "b")
        widths = [ks[0] if final else 0 for ks in sets]
        names = [",".join(METHODS if final else (f"K{k}" for k in ks)) for ks in sets]
        for i in range(SIZE[panel]):
            yield (
                " ".join(map(str, [task, i, *streams(panel, task, i), *widths, *names]))
                + "\n"
            )


def rows(raw):
    lines = iter(raw.splitlines())
    for line in lines:
        w = line.split()
        require(len(w) >= 9 and w[0] == b"W", "expected a new menu")
        task = w[1].decode()
        i, scale, den, setup, permute, oracle, count = map(int, w[2:9])
        values = list(map(int, w[9:]))
        require(
            len(values) == WIDTHS[task] and min(values) >= 0 and max(values) <= den,
            "labels",
        )
        decisions = {}
        for _ in range(count):
            marker, b, name, action, initial, elapsed, trace = next(lines).split(
                maxsplit=6
            )
            key = int(b), name.decode()
            require(marker == b"D" and key not in decisions, "decision")
            decisions[key] = int(action), int(initial), int(elapsed), trace
        yield task, i, scale, den, (setup, permute, oracle), values, decisions


def select(panel, caps, raw):
    payoffs = defaultdict(list)
    expected = list(jobs(panel, caps))
    for job, record in zip(expected, rows(raw), strict=True):
        task, i, _, den, _, values, decisions = record
        require(job.startswith(f"{task} {i} "), "development order")
        require(
            len(decisions) == sum(len(caps[task, b]) for b in BUDGETS),
            "number of candidates",
        )
        for b in BUDGETS:
            for k in caps[task, b]:
                action, _, _, _ = decisions[b, f"K{k}"]
                payoffs[task, b, k].append(Fraction(values[action], den))
    chosen = {}
    output = []
    take = 3 if panel == "development" else 1
    for (task, b), ks in caps.items():
        n = SIZE[panel]
        means = {k: sum(payoffs[task, b, k]) / n for k in ks}
        order = sorted(ks, key=lambda k: (-means[k], k))
        chosen[task, b] = order[:take]
        for j, k in enumerate(order, 1):
            output.append(
                f"{panel}\t{task}\t{b}\t{k}\t{n}\t{float(means[k]):.10f}\t{j}\t{int(j <= take)}\n"
            )
    return chosen, "".join(output)


def write_new(path, data):
    with path.open("xb") as f:
        f.write(data)


def record(path, fields):
    write_new(path, (json.dumps(fields, indent=2, sort_keys=True) + "\n").encode())


def identity(worker, library):
    return {
        "library": digest(library),
        "worker": digest(worker),
        "source": digest(HERE / "source.sha256"),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.system(),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
    }


def run(stage, out, worker, library):
    verify_sources()
    stream_check()
    key = identity(worker, library)
    if stage == "dev":
        out.mkdir()
        record(out / "frozen.json", key)
    else:
        require(json.loads((out / "frozen.json").read_bytes()) == key, "changed build")
    caps = {(task, b): grid(task, b) for task in WIDTHS for b in BUDGETS}
    table = SELECTION
    durations = {}
    hashes = {}
    for panel in SIZE:
        if panel == "a":
            locked = {
                "hashes": hashes.copy(),
                "frozen": digest(out / "frozen.json"),
                "selection": seal(table.encode()),
            }
            if stage == "dev":
                write_new(out / "selection.tsv", table.encode())
                record(out / "dev.json", durations)
                record(out / "selected.json", locked)
                return
            require(
                (out / "selection.tsv").read_bytes() == table.encode(), "caps changed"
            )
            require(
                json.loads((out / "selected.json").read_bytes()) == locked,
                "selection lock",
            )
            record(out / "opened.json", {"selected": digest(out / "selected.json")})
        file = out / f"{panel}.txt.gz"
        if stage == "blind" and panel in ("development", "validation"):
            raw = gzip.decompress(file.read_bytes())
        else:
            start = perf_counter_ns()
            inputs = "".join(jobs(panel, caps)).encode()
            begin = perf_counter_ns()
            raw = subprocess.run(
                [worker.resolve()], input=inputs, stdout=subprocess.PIPE, check=True
            ).stdout
            finish = perf_counter_ns()
            write_new(file, gzip.compress(raw, compresslevel=2, mtime=0))
            durations[panel] = {
                "prepare_ns": begin - start,
                "worker_ns": finish - begin,
                "compress_write_ns": perf_counter_ns() - finish,
            }
        hashes[panel] = digest(file)
        if panel in ("development", "validation"):
            start = perf_counter_ns()
            caps, extra = select(panel, caps, raw)
            table += extra
            if stage == "dev":
                durations[panel]["selection_ns"] = perf_counter_ns() - start
        print(f"{panel} {hashes[panel]}", flush=True)
    record(out / "blind.json", durations)
    record(
        out / "completed.json",
        {"hashes": hashes, "opened": digest(out / "opened.json")},
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("stage", choices=("dev", "blind"))
    args.add_argument("out", type=Path)
    args.add_argument("--worker", type=Path, required=True)
    args.add_argument("--library", type=Path, required=True)
    opt = args.parse_args()
    run(opt.stage, opt.out, opt.worker, opt.library)
