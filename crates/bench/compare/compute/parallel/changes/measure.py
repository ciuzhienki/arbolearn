"""Build, preflight, register or collect the two stages without a change list."""

import argparse
import importlib
import os
import platform
import shutil
import signal
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path

import audit
import schedule as s
from schedule import base as p
from schedule import require


def monitor():
    sys.path.insert(0, str(s.PRICING))
    try:
        return importlib.import_module("capture").watch
    finally:
        sys.path.pop(0)


def pin(cpu):
    require(
        os.sched_getaffinity(0) == {cpu} and os.nice(0) == 15,
        "changed affinity or priority",
    )


def write(log, obj):
    print(p.dump(obj), file=log, flush=True)
    os.fsync(log.fileno())


def run(work, records, lock, dev, portable):
    watch = monitor()
    identity = s.identity(work, dev, portable)
    if not dev:
        proof = lock["preflight"]
        require(
            proof["arm_binary"] == identity["worker"]["binary"]
            and proof["minimum_timer"] > 0
            and proof["pairs"] == 90,
            "development proof",
        )
        identity["preflight"] = proof
    require(lock == identity, "build or sequence drift")
    cpus = sorted(os.sched_getaffinity(0))
    require(len(cpus) == 1 and os.nice(0) == 15, "pin one CPU at nice 15")
    host = s.machine(cpus[0])
    require(dev or host["model"] == "0xd0c", "wrong core")
    require(host["machine"] == lock["worker"]["machine"], "architecture mismatch")
    records.mkdir()
    done = 0
    begin = time.monotonic_ns()
    tmp = None
    proc = {}
    try:
        p.save(
            records / "header.json",
            {"host": host, "lock": lock, "cpu": cpus[0], "nice": 15},
        )
        with (records / "jobs.jsonl").open("x") as log:
            for stage in ("dev",) if dev else ("a", "b"):
                start = time.monotonic_ns()
                write(log, {"stage": stage, "offset": start - begin})
                rows = {}
                refs = {}
                previous = 0
                for job in s.jobs(stage):
                    proc = {}
                    write(log, {"index": done, "job": list(job)})
                    require(
                        time.monotonic_ns() - start < p.LIMIT * 10**9, "stage deadline"
                    )
                    tmp = Path(tempfile.mkdtemp(prefix="case.", dir=work))
                    pin(cpus[0])
                    watch(job, work / "bin" / "worker", tmp, start, proc)
                    stamp = time.monotonic_ns()
                    pin(cpus[0])
                    require(
                        {a.name for a in tmp.iterdir()} == {"out", "err", "stream.bin"},
                        "unexpected files",
                    )
                    path = tmp / "stream.bin"
                    require(path.stat().st_size == job.size, "wrong size")
                    item = {
                        "job": list(job),
                        "process": proc,
                        "raw": (tmp / "out").read_text(encoding="ascii"),
                        "hash": p.fingerprint(path),
                        "audit_start": stamp - start,
                    }
                    if job == job.reference:
                        item["evidence"] = audit.project(job, path.read_bytes())
                    item["audit"] = time.monotonic_ns() - stamp
                    write(log, item)
                    rows[job] = audit.proof(job, item, refs, previous)
                    if dev:
                        require(rows[job]["timer"] > 0, "development timer")
                    previous = item["audit_start"] + item["audit"]
                    shutil.rmtree(tmp)
                    tmp = None
                    done += 1
                    if done % 9 == 0:
                        print(done, stage, job.task, job.feed, flush=True)
                outcomes = (
                    {} if dev else {c: audit.verdict(rows, c) for c in s.CONTRACTS}
                )
                elapsed = time.monotonic_ns() - start
                require(elapsed <= p.LIMIT * 10**9, "campaign deadline")
                action = "done"
                if stage == "a":
                    action = "b" if "pass" in outcomes.values() else "not_attempted"
                write(log, {"elapsed": elapsed, "outcomes": outcomes, "next": action})
                if action != "b":
                    break
        p.save(
            records / "footer.json",
            {
                "finished": done,
                "clock": time.monotonic_ns() - begin,
                "journal": p.fingerprint(records / "jobs.jsonl"),
            },
        )
    except BaseException as error:
        # Keep any failing case intact for private recovery, including partial output.
        failure = {
            "index": done,
            "error": type(error).__name__,
            "process": proc,
            "clock": time.monotonic_ns() - begin,
            "files": {},
        }
        if tmp:
            for name in ("out", "err", "stream.bin"):
                with suppress(OSError):
                    failure["files"][name] = p.fingerprint(tmp / name)
        with suppress(OSError):
            p.save(records / "failed.json", failure)
        with suppress(OSError):
            (work / f"failure-{begin}.txt").write_text(f"{tmp}\n{error!r}\n")
        raise


def terminate(signum, _):
    raise SystemExit(128 + signum)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["build", "smoke", "freeze", "run"])
    cli.add_argument(
        "--arch", default=platform.machine(), choices=["aarch64", "x86_64"]
    )
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--records", type=Path)
    cli.add_argument("--lock", type=Path, default=s.LOCK)
    cli.add_argument("--portable", action="store_true")
    cli.add_argument("--record", action="store_true")
    cli.add_argument("--native", type=Path)
    cli.add_argument("--guest", type=Path)
    cli.add_argument("--assembly", type=Path)
    a = cli.parse_args()
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGHUP, terminate)
    work = a.work.resolve()
    if a.action == "build":
        s.build(work, a.arch)
    elif a.action == "freeze":
        import review

        require(a.native and a.guest and a.assembly, "missing preflight records")
        book = s.identity(work, False)
        book["preflight"] = review.preflight(
            book, a.native, a.guest, s.check_vectors(a.assembly)
        )
        p.save(a.lock, book)
    else:
        dev = a.action == "smoke"
        require(
            a.records and a.record != dev,
            "output required, --record only on a campaign",
        )
        if dev:
            lock = s.identity(work, True, a.portable)
            p.save(work / "dev.json", lock)
        else:
            lock = p.load(a.lock)
        run(work, a.records, lock, dev, a.portable)


if __name__ == "__main__":
    main()
