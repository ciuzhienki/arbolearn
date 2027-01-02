"""Collect new clocks or independently reconstruct the measured work and summaries."""

import argparse
import gzip
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import audit
import report
from scope import (
    CPUS,
    HERE,
    PANELS,
    ROOT,
    base,
    build,
    check,
    flags,
    header,
    open_keys,
    schedule,
    sha,
    sources,
)

PHASES = {"validation": PANELS[:1], "paired": PANELS[1:]}


def command(executable, *args):
    return subprocess.check_output([executable, *map(str, args)], cwd=ROOT)


def perform(folder, cpu, keys, inputs):
    indices, service = schedule(keys)
    times = command(folder / "tester", *(j[2] for j in indices)).decode("ascii")
    rows = []
    if cpu == CPUS[0]:
        for job in service:
            panel, _, task, args = job
            path = inputs["stations" if task == "stations" else panel]
            raw = command(folder / "worker", path, task, *args).decode("ascii")
            rows.append([job, raw.splitlines()])
    return times.splitlines(), rows


def inspect(cpu, keys, times, rows):
    indices, service = schedule(keys)
    index = audit.index(indices, times)
    sessions = {}
    jobs = service if cpu == CPUS[0] else []
    for job, (identity, lines) in zip(jobs, rows, strict=True):
        check(job == identity, "wrong session")
        sessions[tuple(job[:3])] = audit.service(job, lines)
    return index, sessions


def write(records, phase, meta, keys, data, times, rows):
    cpu = meta["arch"]
    check(tuple(keys) == PHASES[phase], "wrong set of panels")
    inspect(cpu, keys, times, rows)
    path = records / f"{cpu}-{phase}.json.gz"
    check(not path.exists(), "collection already exists")
    shared = records / "portable.out"
    audit.portable(data)
    if shared.is_file():
        check(shared.read_bytes() == data, "different portable result")
    else:
        with shared.open("xb") as f:
            f.write(data)
    digest = hashlib.sha256(data).hexdigest()
    collection = {"meta": meta, "portable": digest, "index": times, "service": rows}
    with path.open("xb") as f:
        blob = json.dumps(
            collection, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        f.write(gzip.compress((blob + "\n").encode("ascii"), compresslevel=6, mtime=0))
    print(path.name, len(times), len(rows), path.stat().st_size, sha(path), flush=True)


def read(records, phase, cpu, receipt, data):
    path = records / f"{cpu}-{phase}.json.gz"
    with gzip.open(path, "rt", encoding="ascii") as f:
        row = json.load(f)
    meta = row["meta"]
    check(meta["sources"] == receipt, "wrong source receipt")
    check(meta["arch"] == cpu and meta["flags"] == flags(cpu), "unexpected build")
    check(meta["pinned"] == 1 and meta["rustc"] and meta["python"], "incomplete host")
    names = {"libarbolearn.rlib", "liboriginal.rlib", "tester"}
    if cpu == CPUS[0]:
        names.add("worker")
    pins = meta["binaries"]
    check(set(pins) == names, "missing executable")
    for digest in pins.values():
        check(
            len(digest) == 64 and f"{int(digest, 16):064x}" == digest, "binary checksum"
        )
    check(row["portable"] == hashlib.sha256(data).hexdigest(), "portable mismatch")
    return meta, row["index"], row["service"]


def feed(args, work, cpu, panels):
    if cpu == CPUS[0]:
        return base.prepare(work, args.boards, args.weights, panels)
    return {}


def collect(args, work):
    cpu = platform.machine()
    check(len(os.sched_getaffinity(0)) == 1, "pin one logical CPU")
    phases = [args.phase] if args.phase else list(PHASES)
    programs = args.programs or build(work)
    data = command(programs / "tester", "--portable")
    meta = header(programs, cpu, 1)
    inputs = feed(args, work, cpu, [p for phase in phases for p in PHASES[phase]])
    args.records.mkdir(parents=True, exist_ok=True)
    for phase in phases:
        if phase == "paired":
            read(args.records, "validation", cpu, meta["sources"], data)
        keys = open_keys(PHASES[phase], args.keys)
        times, rows = perform(programs, cpu, keys, inputs)
        write(args.records, phase, meta, keys, data, times, rows)


def compare(work, inputs, keys, times, rows):
    new, entries = perform(work, CPUS[0], keys, inputs)
    check(audit.stable_index(times) == audit.stable_index(new), "index replay failed")
    for (job, old), (actual, lines) in zip(rows, entries, strict=True):
        check(job == actual, "job order changed")
        check(
            audit.stable_service(old) == audit.stable_service(lines),
            f"service replay failed in {job[:3]}",
        )


def review(args, work):
    receipt = sources()
    data = (args.records / "portable.out").read_bytes()
    audit.portable(data)
    schedule(open_keys())  # Reject collisions between phases too.
    if args.replay:
        check(platform.machine() == CPUS[0], "use x86-64 for teacher replay")
        build(work)
        check(command(work / "tester", "--portable") == data, "CPU output mismatch")
        inputs = feed(args, work, CPUS[0], PANELS)
    meta, indices, jobs = {}, {cpu: {} for cpu in CPUS}, {}
    for phase, names in PHASES.items():
        keys = open_keys(names)
        expected = None
        for cpu in CPUS:
            host, times, rows = read(args.records, phase, cpu, receipt, data)
            check(meta.setdefault(cpu, host) == host, "build changed between phases")
            index, items = inspect(cpu, keys, times, rows)
            indices[cpu].update(index)
            jobs.update(items)
            if expected is None:
                expected = audit.stable_index(times)
                if args.replay:
                    compare(work, inputs, keys, times, rows)
            else:
                check(audit.stable_index(times) == expected, "CPU draws disagree")
    tables = report.tables(indices, jobs, meta, data)
    if args.check:
        check(
            {p.stem for p in args.output.glob("*.tsv")} == tables.keys(), "table list"
        )
    else:
        args.output.mkdir(parents=True, exist_ok=True)
    for name, content in tables.items():
        path = args.output / f"{name}.tsv"
        if args.check:
            check(path.read_bytes() == content.encode("ascii"), f"changed table {name}")
        else:
            with path.open("x", encoding="ascii") as f:
                f.write(content)
    print(
        len(jobs), "service jobs and", sum(map(len, indices.values())), "index records"
    )
    if args.replay:
        print("Regenerated the non-clock results and both CPU signatures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--boards", type=Path, default=base.GO)
    parser.add_argument("--weights", type=Path, default=base.NEURAL)
    parser.add_argument("--output", type=Path, default=HERE / "tables")
    parser.add_argument("--keys", type=Path)
    parser.add_argument("--phase", choices=PHASES)
    parser.add_argument("--record", action="store_true")
    parser.add_argument(
        "--programs", type=Path, help="use one frozen build for both collection phases"
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.record:
        check(not (args.check or args.replay), "separate collection and review")
    else:
        check(
            not (args.keys or args.programs or args.phase),
            "review uses the disclosure and a fresh build",
        )
    with TemporaryDirectory(prefix="arbolearn-discoveries-") as tmp:
        if args.record:
            collect(args, Path(tmp))
        else:
            review(args, Path(tmp))


if __name__ == "__main__":
    main()
