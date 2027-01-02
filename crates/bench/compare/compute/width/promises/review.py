"""Verify the complete evidence or run a new, separately priced collection."""

import argparse
import gzip
import json
import os
import resource
import subprocess
import time
from pathlib import Path

from analysis import choose, development, selection
from panels import digest, stage, unpack
from report import Report
from world import HERE, jobs, require

ROOT = HERE.parents[5]
SYNTHETIC = b"L 0 0 0 0\nF 1 0 1 1\n"


def sources():
    lock = json.loads((HERE / "freeze.json").read_bytes())
    inventory = (HERE / "source.sha256").read_bytes()
    require(digest(inventory) == lock["sources"], "source inventory")
    seen = set()
    for line in inventory.decode("ascii").splitlines():
        sha, name = line.split("  ")
        path = ROOT / name
        seen.add(path)
        require(
            path.is_relative_to(ROOT)
            and path.resolve() == path
            and digest(path.read_bytes()) == sha,
            "source " + name,
        )
    required = {HERE / n for n in ["protocol.md", "commitments.json"]}
    for suffix in ("rs", "py"):
        required.update(HERE.glob("*." + suffix))
    required.update(
        HERE.parent / file
        for file in (
            "redraw/build.py",
            "redraw/redraw.rs",
            "prediction/build.py",
            "defaults/method.rs",
            "oracle.py",
            "plan.py",
        )
    )
    required.add(HERE.parents[1] / "parallel/segments/build.py")
    required.update(
        ROOT / file
        for file in ("src/lib.rs", "src/search.rs", "src/search/_backup/_mean.rs")
    )
    require(required <= seen, "incomplete inventory")
    require(
        sum(p.is_relative_to(ROOT / "src") for p in seen) == lock["library_inputs"],
        "library inputs",
    )
    return lock


def evidence(text):
    """Drop only the named clock positions, keeping work counts, actions, and bits."""
    for row in text.splitlines():
        items = row.split()
        if not items:
            continue
        if items[0] in ("C", "D"):
            del items[-1]
        elif items[0] == "S":
            del items[3:9]
        elif items[0] != "B":
            require(items[0].isdigit() and len(items) == 2, "label")
            del items[0]
        yield " ".join(items)


def store(folder, name, data):
    with (folder / name).open("xb") as f:
        f.write(data)
    print(name, len(data), digest(data), flush=True)


def inventory(records, files):
    entries = list(records.iterdir())
    require(
        sorted(p.name for p in entries) == sorted(files)
        and all(p.is_file() and not p.is_symlink() for p in entries),
        "archive contents",
    )
    for signature, suffix in [(False, "records"), (True, "decisions")]:
        lines = []
        for file in files:
            data = (
                ("\n".join(evidence(unpack(records, file))) + "\n").encode()
                if signature
                else (records / file).read_bytes()
            )
            lines.append(f"{digest(data)}  {file}\n")
        yield suffix + ".sha256", "".join(lines).encode()


def collect(worker, mode, keys, records, file, output):
    start = time.perf_counter()
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = subprocess.run(
        [worker, mode], input=keys, stdout=subprocess.PIPE, check=False
    )
    u = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(
        mode,
        f"wall={time.perf_counter() - start:.6f}",
        f"user={u.ru_utime - usage.ru_utime:.6f}",
        f"system={u.ru_stime - usage.ru_stime:.6f}",
    )
    packed = gzip.compress(result.stdout, compresslevel=6, mtime=0)
    store(records, file, packed)
    store(output, file + ".sha256", f"{digest(packed)}  {file}\n".encode())
    result.check_returncode()


def screen(records, output=None, worker=None, initial=None, *, source=False):
    """Commit the development choice before constructing the next inputs."""
    if source or worker:
        lock = sources()
    salts = {} if initial else json.loads((HERE / "reveals.json").read_bytes())
    report = Report()
    files = []
    used = {}
    if worker:
        worker = worker.resolve(strict=True)
        cpus = os.sched_getaffinity(0)
        require(len(cpus) == 1, "pin collection to a single CPU")
        print("worker CPU", min(cpus), flush=True)
        records.mkdir(parents=True)
        output.mkdir(parents=True)
    else:
        require(records.is_dir() and not records.is_symlink(), "missing archive")
    for name in ("dev", "validation"):
        if initial:
            salts[name] = (initial / name).read_bytes().hex()
        used[name] = salts[name]
        if worker:
            keys = ("\n".join(jobs(salts, name)) + "\n").encode()
        for mode in ("search", "labels"):
            file = f"{name}-{mode}.gz"
            files.append(file)
            if worker:
                if initial:
                    require(
                        digest(worker.read_bytes()) == lock["worker"], "initial worker"
                    )
                collect(worker, mode, keys, records, file, output)
        start = time.perf_counter()
        data, solver = stage(records, salts, name, check=not worker)
        print(name, f"replay={time.perf_counter() - start:.6f}", flush=True)
        if name == "dev":
            chosen = choose(data)
            advance, _ = development(data)
            table = selection(chosen, advance).encode()
            if not initial:
                require((HERE / "selection.tsv").read_bytes() == table, "controls")
            if worker:
                store(output, "selection.tsv", table)
        report.panel(data, solver, name, chosen)
        if not advance:
            break
    if not initial:
        require(used == salts, "unexpected salt")
    if worker:
        store(output, "reveals.json", (json.dumps(used, indent=2) + "\n").encode())
    for file, text in inventory(records, files):
        if not initial and (not worker or file == "decisions.sha256"):
            require((HERE / file).read_bytes() == text, "mismatch " + file)
        if worker:
            store(output, file, text)
    report.publish(output or HERE, check=not worker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--fresh", type=Path, help="new directory for repeat summaries")
    parser.add_argument(
        "--initial",
        type=Path,
        help="initial collection directory with one raw salt per stage",
    )
    parser.add_argument("--source", action="store_true")
    args = parser.parse_args()
    if bool(args.worker) != bool(args.fresh) or (args.initial and not args.worker):
        parser.error("use --worker and --fresh together for collection")
    screen(args.records, args.fresh, args.worker, args.initial, source=args.source)
