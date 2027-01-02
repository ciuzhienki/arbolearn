"""Collect whole prediction sessions on a reserved Linux GPU."""

import argparse
import contextlib
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import plan as p
from plan import d

# isort: split

import collect as host
import runtime
from waves import monitor


def core(i):
    d.check(i in os.sched_getaffinity(0), "unavailable CPU")
    return [i, *host.core(i)]


def run(binary, cpu, path):
    start = time.monotonic_ns()
    with (
        (path / "stdout").open("xb") as log,
        subprocess.Popen(
            ["taskset", "-c", str(cpu), binary, path],
            env=runtime.environment(),
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as child,
    ):
        try:
            signal.alarm(runtime.TIMEOUT)
            _, exitcode, r = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(exitcode)
        finally:
            signal.alarm(0)
            if child.returncode is None:
                child.kill()
    return {
        "start": start,
        "stop": time.monotonic_ns(),
        "exit": child.returncode,
        "rss_kib": r.ru_maxrss,
        "cpu_ns": round(1e9 * (r.ru_utime + r.ru_stime)),
    }


def collect(work, inputs, out, cpu, sensor, fresh):
    d.check(
        fresh or not (p.HERE / "records.sha256").exists(),
        "registered attempt already archived",
    )
    identity = p.identity()
    build = d.load(work / "build.json")
    binary = work / "worker"
    d.check(d.sha(binary) == build["binary"], "changed worker")
    started = time.monotonic_ns()
    panel = d.features(inputs)
    prep = time.monotonic_ns() - started
    claim = {
        **identity,
        "build": d.digest(d.canonical(build)),
        "fresh": fresh,
        "cpu": core(cpu),
        "sensor": core(sensor),
        "environment": runtime.ENV,
        "libraries": runtime.libraries(),
        "timeout": runtime.TIMEOUT,
        "before": runtime.idle(),
        "board": monitor.board(),
        "utc_ns": time.time_ns(),
        "start": time.monotonic_ns(),
    }
    p.verify(build, claim, fresh)
    out.mkdir(parents=True)
    d.save(out / "claim.json", claim)
    status = {"complete": False, "runs": [], "samples": [], "features_ns": prep}
    try:
        jobs = p.jobs()
        d.save(out / "jobs.json", jobs)
        d.save(out / "build.json", build)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            started = time.monotonic_ns()
            d.write(root / "features.f32", panel)
            d.write(root / "final.f32", (inputs / "final.f32").read_bytes())
            status["stage_ns"] = time.monotonic_ns() - started
            d.check(
                d.sha(root / "final.f32") == d.forward.source.FILES["final.f32"],
                "weights",
            )
            with host.sampling(sensor, status):
                for i, job in enumerate(jobs):
                    folder = root / f"{i:02}"
                    folder.mkdir()
                    d.save(folder / "job.json", job)
                    result = folder / "results.json"
                    try:
                        stats = run(binary, cpu, folder)
                        status["runs"].append(stats)
                        stats["after"] = runtime.idle()
                        runtime.exclusive(stats["after"])
                        d.check(
                            stats["exit"] == 0 and result.is_file(),
                            f"worker {i} failed",
                        )
                    except BaseException as exc:
                        status["failure"] = {"job": i, "type": type(exc).__name__}
                        log = folder / "stdout"
                        if log.exists():
                            err = log.read_text(errors="replace")
                            for base in (root, work, d.ROOT, Path.home()):
                                err = err.replace(str(base), "<folder>")
                            d.write(out / "failure.txt", err.encode())
                        raise
                    finally:
                        if result.is_file():
                            d.write(out / f"{i:02}.json", result.read_bytes())
            d.check(
                d.sha(root / "features.f32") == identity["panel"]
                and d.sha(root / "final.f32") == d.forward.source.FILES["final.f32"],
                "changed temporary files",
            )
        status["after"] = runtime.idle()
        runtime.exclusive(status["after"])
        d.check(
            p.identity() == identity
            and d.sha(binary) == build["binary"]
            and runtime.libraries() == claim["libraries"]
            and d.features(inputs) == panel,
            "inputs changed",
        )
        status["complete"] = True
    except BaseException as exc:
        status.setdefault("failure", {"type": type(exc).__name__})
        if "after" not in status:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                status["after"] = runtime.idle()
        raise
    finally:
        status["stop"] = time.monotonic_ns()
        d.save(out / "status.json", status)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "input", "records"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("cpu", "sensor"):
        cli.add_argument("--" + name, type=int, required=True)
    cli.add_argument("--fresh", action="store_true")
    args = cli.parse_args()
    signal.signal(signal.SIGALRM, host.terminate)
    signal.signal(signal.SIGTERM, host.terminate)
    collect(
        args.work.resolve(),
        args.input.resolve(),
        args.records.absolute(),
        args.cpu,
        args.sensor,
        args.fresh,
    )
