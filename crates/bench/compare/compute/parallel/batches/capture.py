"""Freeze one worker or collect the bounded hardware screen exactly once."""

import argparse
import os
import platform
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import decode
import panels as p
import review
from panels import require


def write(path, value):
    with path.open("x") as f:
        print(p.dump(value), file=f)


def metadata(worker_cpu):
    cpu = next(
        s.split(":", 1)[1].strip()
        for s in Path("/proc/cpuinfo").read_text().splitlines()
        if s.startswith("model name")
    )
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    ).strip()
    affinity = sorted(os.sched_getaffinity(0))
    require(
        len(affinity) == 1 and worker_cpu not in affinity and worker_cpu >= 0,
        "use two distinct host threads",
    )
    return {
        "machine": platform.machine(),
        "cpu": cpu,
        "cpu_index": worker_cpu,
        "monitor_index": affinity[0],
        "nice": os.nice(0),
        "gpu": gpu,
        "python": platform.python_version(),
        "shared_cache": bool(os.environ.get("CUDA_CACHE_PATH")),
        "cache_disabled": os.environ.get("CUDA_CACHE_DISABLE", "0") != "0",
    }


class Monitor:
    """Record coarse device samples alongside exact array lengths and process RSS."""

    def __init__(self, start):
        self.start = start
        self.samples = []
        self.buffer = b""
        self.process = None

    def __enter__(self):
        self.process = subprocess.Popen(
            [
                "setpriv",
                "--pdeathsig",
                "SIGKILL",
                "stdbuf",
                "-oL",
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-lms",
                "200",
            ],
            stdout=subprocess.PIPE,
        )
        try:
            os.set_blocking(self.process.stdout.fileno(), False)
            for _ in range(100):
                self.poll()
                if self.samples:
                    return self
                time.sleep(0.02)
            raise TimeoutError("no device readings")
        except BaseException:
            self.close()
            raise

    def poll(self):
        require(self.process.poll() is None, "monitor exited")
        self.buffer += self.process.stdout.read() or b""
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            used, busy = map(int, line.split(b","))
            self.samples.append([time.monotonic_ns() - self.start, used, busy])
            require(0 <= used < 3072 and 0 <= busy <= 100, "device sample")

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()

    def __exit__(self, *_):
        self.close()


def supervise(command, folder, start, deadline, poll, diagnostic):
    with (folder / "stdout").open("xb") as out, (folder / "stderr").open("xb") as err:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", TMPDIR=str(folder))
        t = time.monotonic_ns()
        diagnostic["start_ns"] = t - start
        try:
            with subprocess.Popen(
                command,
                cwd=folder,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                env=env,
            ) as process:
                try:
                    while True:
                        pid, status, usage = os.wait4(process.pid, os.WNOHANG)
                        if pid:
                            process.returncode = os.waitstatus_to_exitcode(status)
                            break
                        poll()
                        if time.monotonic_ns() >= min(deadline, t + p.TIMEOUT * 10**9):
                            raise TimeoutError("collection deadline")
                        time.sleep(0.01)
                finally:
                    if process.returncode is None:
                        try:
                            os.kill(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        _, status, usage = os.wait4(process.pid, 0)
                        process.returncode = os.waitstatus_to_exitcode(status)
                    diagnostic.update(
                        {
                            "exit": process.returncode,
                            "rss_kib": usage.ru_maxrss,
                            "cpu_ns": round((usage.ru_utime + usage.ru_stime) * 1e9),
                        }
                    )
        finally:
            end = time.monotonic_ns()
            diagnostic.update(
                {
                    "end_ns": end - start,
                    "stderr_sha256": p.sha(folder / "stderr"),
                    "stdout_sha256": p.sha(folder / "stdout"),
                }
            )
    require(end <= min(deadline, t + p.TIMEOUT * 10**9), "process deadline")
    require(usage.ru_maxrss * 1024 < 2 * p.GIB, "process peak")
    require(
        not process.returncode and not (folder / "stderr").stat().st_size,
        "worker failed or wrote diagnostics",
    )


def collect(exe, job, folder, start, deadline, poll, diagnostic, worker_cpu):
    require(p.fits(job.n, job.w, job.h), "preflight failed")
    command = [
        "setpriv",
        "--pdeathsig",
        "SIGKILL",
        "taskset",
        "-c",
        str(worker_cpu),
        exe,
        *job.command(),
    ]
    supervise(command, folder, start, deadline, poll, diagnostic)
    raw = (folder / "stdout").read_text(encoding="ascii")
    parsed = decode.parse(job, raw)
    files = {}
    for name in decode.expected_files(job, parsed["work"]):
        poll()
        path = folder / name
        t = time.monotonic_ns()
        digest = p.sha(path)
        files[name] = {
            "size": path.stat().st_size,
            "sha256": digest,
            "hash_ns": time.monotonic_ns() - t,
        }
    require(
        {f.name for f in folder.iterdir()} == {*files, "stdout", "stderr"},
        "unexpected output",
    )
    decode.check_files(job, parsed["work"], files)
    return {"job": list(job), "process": diagnostic, "raw": raw, "files": files}


def append(f, value):
    print(p.dump(value), file=f, flush=True)


def terminate(signum, _):
    raise SystemExit(128 + signum)


def run(work, records, lock, worker_cpu):
    require(lock == p.identity(work), "build, source or job sequence differs from lock")
    records.mkdir(exist_ok=False)
    start = time.monotonic_ns()
    deadline = start + p.LIMIT * 10**9
    monitor = Monitor(start)
    index = -1
    folder = None
    phase = "prepare"
    diagnostic = {}
    try:
        require(time.get_clock_info("monotonic").resolution <= 1e-9, "clock resolution")
        info = metadata(worker_cpu)
        require(
            info["shared_cache"] and not info["cache_disabled"],
            "enable a shared driver cache",
        )
        write(
            records / "header.json",
            {
                "machine": info,
                "lock": lock,
                "limits": [p.LIMIT, p.TIMEOUT, 2 * p.GIB, 3 * p.GIB],
            },
        )
        completed = {}
        previous = 0
        with monitor, (records / "jobs.jsonl").open("x") as log:
            for index, job in enumerate(p.jobs()):
                diagnostic = {}
                folder = None
                phase = "start"
                append(log, {"begin": index, "job": list(job)})
                require(time.monotonic_ns() < deadline, "campaign deadline")
                monitor.poll()
                folder = Path(tempfile.mkdtemp(prefix="request.", dir=work))
                phase = "collect"
                item = collect(
                    work / "worker",
                    job,
                    folder,
                    start,
                    deadline,
                    monitor.poll,
                    diagnostic,
                    worker_cpu,
                )
                phase = "verify"
                append(log, item)
                os.fsync(log.fileno())
                completed[job] = review.validate_record(job, item, previous)
                previous = diagnostic["end_ns"] + sum(
                    v["hash_ns"] for v in item["files"].values()
                )
                review.cross(
                    {k: v for k, v in completed.items() if k[:-2] == job[:-2]},
                    partial=True,
                )
                phase = "cleanup"
                shutil.rmtree(folder)
                folder = None
                print(index, job.method, job.n, job.w, job.h, job.variant, flush=True)
            monitor.poll()
        phase = "complete"
        review.cross(completed)
        elapsed = time.monotonic_ns() - start
        require(elapsed <= p.LIMIT * 10**9, "campaign deadline")
        write(
            records / "footer.json",
            {
                "elapsed_ns": elapsed,
                "jobs_sha256": p.sha(records / "jobs.jsonl"),
                "samples": monitor.samples,
                "finished": index + 1,
            },
        )
    except BaseException as exc:
        write(
            records / "failed.json",
            {
                "index": index,
                "type": type(exc).__name__,
                "phase": phase,
                "process": diagnostic,
                "elapsed_ns": time.monotonic_ns() - start,
                "samples": monitor.samples,
            },
        )
        # Paths and exception details stay in the private build directory.
        with (work / f"failure-{start}.txt").open("x") as private:
            print(index, phase, folder, repr(exc), file=private)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run"])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=p.LOCK)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--worker-cpu", type=int)
    args = parser.parse_args()
    work = args.work.resolve()
    if args.action == "freeze":
        require(not args.record and not args.records, "freeze only")
        write(args.lock, p.identity(work))
    else:
        require(args.record and args.records, "explicit --record and --records needed")
        require(args.worker_cpu is not None, "worker CPU missing")
        signal.signal(signal.SIGTERM, terminate)
        run(work, args.records, p.load(args.lock), args.worker_cpu)


if __name__ == "__main__":
    main()
