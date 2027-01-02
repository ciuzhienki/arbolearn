"""Open only eligible panels, lock each selection, and verify a new or archived run."""

import argparse
import gzip
import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path

from check import require
from panels import (
    HERE,
    OLD,
    decode,
    digest,
    gate,
    inputs,
    order,
    request,
    reveal,
    select,
    source,
    verify,
)
from tables import fit_rows, new_tables, render, screen

FLAGS = "--edition 2024 -Copt-level=3 -Dwarnings -Coverflow-checks=yes"


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def stamp():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (
        time.perf_counter_ns(),
        time.process_time_ns(),
        round(1e9 * (children.ru_utime + children.ru_stime)),
    )


def interval(a, b):
    return [y - x for x, y in zip(a, b, strict=True)]


def resources():
    require(
        len(os.sched_getaffinity(0)) == 1 and os.nice(0) > 0,
        "one low-priority CPU required",
    )


def publish(path, payload):
    """Do not replace a completed observation or silently discard an interrupted write."""
    pending = path.with_suffix(path.suffix + ".part")
    require(not path.exists(), "existing observation")
    with pending.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    pending.rename(path)


def environment(worker):
    cpu = Path("/proc/cpuinfo").read_text().splitlines()
    return {
        "machine": platform.machine(),
        "platform": platform.system(),
        "python": platform.python_version(),
        "cpu": next(
            (
                line.split(":", 1)[1].strip()
                for line in cpu
                if line.startswith("model name")
            ),
            "unknown",
        ),
        "affinity": sorted(os.sched_getaffinity(0)),
        "nice": os.nice(0),
        "load": os.getloadavg(),
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "flags": FLAGS,
        "source": digest(source().encode()),
        "worker": digest(worker.read_bytes()),
    }


def signatures(data):
    return "".join(
        f"{digest(file.read_bytes())}  {file.name}\n" for file in sorted(data.iterdir())
    )


def cycle(folder, worker, keys, stop, resume=False):
    require((HERE / "source.sha256").read_text() == source(), "source changed")
    lock = digest(source().encode())
    build = (folder / "environment.json").read_bytes()
    meta = json.loads(build)
    require(meta["source"] == lock and meta["flags"] == FLAGS, "build and source")
    names = set()
    journal = {}
    seen = {}
    models = {}
    tables = new_tables()
    origin = None
    identities = {}
    session = time.time_ns()

    def stage(phase, split):
        nonlocal models, lock, origin
        if worker:
            resources()
            require(meta["worker"] == digest(worker.read_bytes()), "worker changed")
            require(not list(folder.glob("*.part")), "incomplete write")
        begin = stamp()
        # Commit the previous panel before reading this key. Half and revisit reuse prior keys.
        key = reveal(keys, split)
        plans = inputs(key, split)
        require(len(set(plans)) == len(plans), "duplicate input")
        for p in plans:
            require(identities.setdefault(p, split) == split, "split overlap")
        jobs = [order(key, i, phase, models) for i in range(len(plans))]
        payload = request(plans, jobs)
        log = folder / (phase + ".gz")
        receipt = folder / (phase + ".json")
        names.update((log.name, receipt.name))
        expected = {
            "stage": phase,
            "input": digest(payload),
            "parent": lock,
            "build": digest(build),
        }
        fresh = worker and not (resume and receipt.is_file())
        if fresh and not (resume and log.is_file()):
            require(not log.exists() and not receipt.exists(), "existing panel")
            load = os.getloadavg()
            before = stamp()
            raw = subprocess.run(
                [worker], input=payload, stdout=subprocess.PIPE, check=True
            ).stdout
            finish = stamp()
            capture = {
                "binding": expected,
                "load": load,
                "session": session,
                "ns": [interval(begin, before), interval(before, finish)],
                "raw": digest(raw),
            }
            publish(log, gzip.compress(encode(capture) + raw, compresslevel=6, mtime=0))
        else:
            finish = stamp()
        preamble, raw = gzip.decompress(log.read_bytes()).split(b"\n", 1)
        capture = json.loads(preamble)
        require(
            capture["binding"] == expected and capture["raw"] == digest(raw),
            "unbound observation",
        )
        rows, nanos = decode(raw, jobs)
        decoded = stamp()
        if phase in ("fit", "half"):
            seen[phase] = rows
            models, detail = select(plans, seen["fit"], seen.get("half"))
        else:
            if phase == "develop":
                seen[phase] = rows
            detail = gate(
                rows,
                phase,
                seen["develop"] if phase == "revisit" else None,
                [rule for rule in OLD if first[rule[0]] != models[rule[0]]]
                if phase == "transfer"
                else (),
            )
        chosen = stamp()
        verify(plans, rows, phase, models)
        checked = stamp()
        if phase in ("fit", "half"):
            fit_rows(tables, phase, plans, rows, nanos, detail)
        else:
            origin = screen(tables, phase, plans, rows, nanos, origin)
        reported = stamp()
        selection = {
            "parent": lock,
            "input": digest(payload),
            "observations": digest(encode(rows)),
            "models": models,
            "result": detail,
            "stage": phase,
        }
        lock = digest(encode(selection))
        journal[phase] = lock
        header = {
            "decision": selection,
            "lock": lock,
            "build": digest(build),
            "record": digest(log.read_bytes()),
            "session": capture["session"],
            "load": capture["load"],
        }
        if fresh:
            clocks = capture["ns"] + [
                interval(a, b)
                for a, b in zip(
                    (finish, decoded, chosen, checked),
                    (decoded, chosen, checked, reported),
                    strict=True,
                )
            ]
            publish(receipt, encode({**header, "ns": clocks, "verified_in": session}))
        record = json.loads(receipt.read_bytes())
        clocks = record.pop("ns")
        require(
            type(record.pop("verified_in", None)) is int
            and clocks[:2] == capture["ns"],
            "capture clocks",
        )
        require(record == header, "selection lock")
        require(
            len(clocks) == 6
            and all(
                len(row) == 3
                and row[0] > 0
                and all(type(c) is int and c >= 0 for c in row)
                for row in clocks
            ),
            "phase clock",
        )
        print(phase, lock, detail, flush=True)
        return detail

    stage("fit", "fit")
    first = models
    decision = stage("develop", "develop")
    if decision["revise"] and stop != "develop":
        stage("half", "fit")
        if models["G"] != first["G"]:
            decision = stage("revisit", "develop")
    if decision["pass"] and stop == "all":
        models = {
            **models,
            **{
                rule: first[rule[0]]
                for rule in OLD
                if first[rule[0]] != models[rule[0]]
            },
        }
        stage("transfer", "transfer")
    return names, journal, tables


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--records", required=True, type=Path)
    cli.add_argument("--worker", type=Path)
    cli.add_argument("--keys", type=Path, default=HERE)
    cli.add_argument("--stop", choices=("develop", "revision", "all"), default="all")
    cli.add_argument("--retrained", action="store_true")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--export", type=Path)
    args = cli.parse_args()
    path = args.records
    if args.worker:
        resources()
        require((HERE / "source.sha256").read_text() == source(), "source changed")
        worker = args.worker.absolute()
        if args.resume:
            env = environment(worker)
            prior = json.loads((path / "environment.json").read_bytes())
            require(
                all(prior[k] == v for k, v in env.items() if k != "load"),
                "changed build",
            )
        else:
            require(
                not worker.exists() and not worker.is_symlink(),
                "expected fresh binary path",
            )
            path.mkdir(parents=True, exist_ok=False)
            start = stamp()
            subprocess.run(
                ["rustc", *FLAGS.split(), "worker.rs", "-o", worker],
                check=True,
                cwd=HERE,
            )
            compile_ns = interval(start, stamp())
            env = {**environment(worker), "build_ns": compile_ns}
            publish(path / "environment.json", encode(env))
    else:
        worker = None
        require(path.is_dir() and not args.resume, "expected archive")
        require(args.stop == "all", "a partial archival check cannot pass")
        if not args.retrained:
            require(
                signatures(path) == (HERE / "records.sha256").read_text(), "archive"
            )
    names, journal, tables = cycle(path, worker, args.keys, args.stop, args.resume)
    names.add("environment.json")
    require(names == {p.name for p in path.iterdir()}, "record list")
    if not worker or args.retrained:
        require(
            journal == json.loads((HERE / "locks.json").read_text()), "semantic locks"
        )
    if not worker and not args.retrained:
        for name, report in render(tables):
            require((HERE / name).read_text() == report, name)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        (args.export / "locks.json").write_bytes(encode(journal))
        (args.export / "records.sha256").write_text(signatures(path))
        for name, report in render(tables):
            (args.export / name).write_text(report)
    print("Through", next(reversed(journal)))


if __name__ == "__main__":
    main()
