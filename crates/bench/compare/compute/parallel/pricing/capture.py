"""Build offline, run development checks, or explicitly record one frozen panel."""

import argparse
import os
import platform
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import ledger
import plan as p
import review
from plan import require


def watch(job, executable, temp, start, proc):
    now = time.monotonic_ns
    with (temp / "out").open("xb") as out, (temp / "err").open("xb") as err:
        begin = now()
        proc["start"] = begin - start
        try:
            with subprocess.Popen(
                ["setpriv", "--pdeathsig", "SIGKILL", *job.command(executable)],
                cwd=temp,
                stdout=out,
                stderr=err,
                stdin=subprocess.DEVNULL,
            ) as child:
                try:
                    while True:
                        pid, status, usage = os.wait4(child.pid, os.WNOHANG)
                        if pid:
                            child.returncode = os.waitstatus_to_exitcode(status)
                            break
                        t = now()
                        if (
                            t - begin >= p.TIMEOUT * 10**9
                            or t - start >= p.LIMIT * 10**9
                        ):
                            raise TimeoutError("process deadline")
                        time.sleep(0.003)
                finally:
                    if child.returncode is None:
                        try:
                            os.kill(child.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        _, status, usage = os.wait4(child.pid, 0)
                        child.returncode = os.waitstatus_to_exitcode(status)
                    proc.update(
                        exit=child.returncode,
                        rss=usage.ru_maxrss,
                        cpu=round((usage.ru_stime + usage.ru_utime) * 1e9),
                    )
        finally:
            proc["end"] = now() - start
            proc["stdout"] = p.fingerprint(temp / "out")
            proc["stderr"] = p.fingerprint(temp / "err")
    require(
        proc["exit"] == 0 and proc["rss"] < p.RSS and proc["stderr"] == p.sha(b""),
        "worker exit, memory or diagnostics",
    )


def capture(work, records, lock, portable=False):
    dev = lock["development"]
    require(p.identity(work, dev, portable) == lock, "registration drift")
    require(platform.machine() == lock["build"]["machine"], "target architecture")
    cpu = sorted(os.sched_getaffinity(0))
    require(len(cpu) == 1 and os.nice(0) == 15, "pin one CPU and use nice 15")
    records.mkdir()
    start = time.monotonic_ns()
    index = -1
    proc = {}
    temp = None
    try:
        model = next(
            s.split(":", 1)[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith(("model name", "CPU part"))
        )
        p.save(
            records / "header.json",
            {
                "lock": lock,
                "cpu": cpu[0],
                "nice": 15,
                "model": model,
                "python": platform.python_version(),
                "machine": platform.machine(),
            },
        )
        refs = {}
        previous = 0
        with (records / "jobs.jsonl").open("x") as log:
            for index, job in enumerate(p.jobs(dev)):
                proc = {}
                print(p.dump({"begin": index, "job": list(job)}), file=log, flush=True)
                require(time.monotonic_ns() - start < p.LIMIT * 10**9, "deadline")
                temp = Path(tempfile.mkdtemp(dir=work, prefix="feed."))
                watch(job, work / "worker", temp, start, proc)
                stamp = time.monotonic_ns()
                require(
                    {f.name for f in temp.iterdir()} == {"output.bin", "out", "err"},
                    "worker outputs",
                )
                path = temp / "output.bin"
                require(path.stat().st_size == job.size, "incorrect output length")
                item = {
                    "job": list(job),
                    "process": proc,
                    "raw": (temp / "out").read_text(encoding="ascii"),
                    "hash": p.fingerprint(path),
                }
                if job.method == "oracle":
                    item["evidence"] = ledger.parse(job, path.read_bytes())
                    refs[job] = item
                item["audit_ns"] = time.monotonic_ns() - stamp
                print(p.dump(item), file=log, flush=True)
                os.fsync(log.fileno())
                review.check(job, item, refs[job._replace(method="oracle")], previous)
                if job.method == "oracle":
                    review.cross(refs)
                previous = proc["end"] + item["audit_ns"]
                shutil.rmtree(temp)
                temp = None
                if index % 11 == 10:
                    print(index + 1, job.n, job.w, job.feed, flush=True)
        elapsed = time.monotonic_ns() - start
        require(elapsed <= p.LIMIT * 10**9, "campaign deadline")
        p.save(
            records / "footer.json",
            {
                "clock": elapsed,
                "journal": p.fingerprint(records / "jobs.jsonl"),
                "finished": index + 1,
            },
        )
    except BaseException as e:
        p.save(
            records / "failed.json",
            {
                "index": index,
                "error": type(e).__name__,
                "process": proc,
                "clock": time.monotonic_ns() - start,
            },
        )
        (work / f"failure-{start}.txt").write_text(f"{temp}\n{e!r}\n")
        raise


def terminate(signum, _):
    raise SystemExit(128 + signum)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("build", "smoke", "freeze", "run"))
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--records", type=Path)
    cli.add_argument("--lock", type=Path, default=p.LOCK)
    cli.add_argument("--record", action="store_true")
    cli.add_argument("--portable", action="store_true")
    cli.add_argument(
        "--arch", choices=("x86_64", "aarch64"), default=platform.machine()
    )
    a = cli.parse_args()
    require(not a.portable or a.action in ("smoke", "run"), "runner only")
    work = a.work.resolve()
    signal.signal(signal.SIGTERM, terminate)
    if a.action == "build":
        p.build(work, a.arch)
    elif a.action == "smoke":
        require(a.records and not a.record, "development output required")
        lock = p.identity(work, True, a.portable)
        p.save(work / "development.json", lock)
        capture(work, a.records, lock, a.portable)
    elif a.action == "freeze":
        lock = p.identity(work, False)
        require(lock["build"]["machine"] == "aarch64", "registration requires Arm")
        p.save(a.lock, lock)
    else:
        require(a.records and a.record, "explicit --record required")
        lock = p.load(a.lock)
        require(lock["development"] is False, "wrong lock")
        capture(work, a.records, lock, a.portable)


if __name__ == "__main__":
    main()
