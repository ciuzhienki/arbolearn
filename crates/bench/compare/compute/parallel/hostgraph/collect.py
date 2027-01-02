"""Collect one complete development screen on an exclusive Linux CUDA device."""

import argparse
import contextlib
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from threading import Thread

import design as d
import runtime
from waves import monitor


def core(cpu):
    folder = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    return [int((folder / f).read_text()) for f in ("physical_package_id", "core_id")]


@contextlib.contextmanager
def sampling(cpu, status):
    cmd = [
        "taskset",
        "-c",
        str(cpu),
        "stdbuf",
        "-oL",
        *monitor.query(monitor.FIELDS),
        "-lms",
        "100",
    ]
    try:
        child = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, text=True, errors="replace"
        )
    except OSError as exc:
        status["monitor"] = {"state": "unavailable", "errno": exc.errno}
        yield
        return

    def receive():
        for row in child.stdout:
            status["samples"].append([time.monotonic_ns(), row.strip()])

    with child:
        reader = Thread(target=receive)
        try:
            reader.start()
            yield
        finally:
            active = child.poll() is None
            if active:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            if reader.ident is not None:
                reader.join()
            status["monitor"] = {
                "state": "stopped" if active else "exited",
                "exit": child.returncode,
            }


def terminate(signum, _frame):
    if signum == signal.SIGALRM:
        raise TimeoutError("worker timed out")
    raise InterruptedError("collection stopped")


def run(binary, cpu, folder):
    env = {**runtime.environment(), "HOSTGRAPH_DIR": str(folder)}
    args = [
        "taskset",
        "-c",
        str(cpu),
        binary,
        "--exact",
        "--ignored",
        d.TEST,
        "--test-threads=1",
    ]
    log = folder / "stdout"
    with log.open("xb") as output:
        start = time.monotonic_ns()
        with subprocess.Popen(
            args, env=env, stdout=output, stderr=subprocess.STDOUT
        ) as child:
            handler = signal.signal(signal.SIGALRM, terminate)
            try:
                signal.alarm(runtime.TIMEOUT)
                _, status, usage = os.wait4(child.pid, 0)
                child.returncode = os.waitstatus_to_exitcode(status)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, handler)
                if child.returncode is None:
                    child.kill()
        stop = time.monotonic_ns()
    return {
        "start": start,
        "stop": stop,
        "wall_ns": stop - start,
        "exit": child.returncode,
        "cpu_ns": round(1e9 * (usage.ru_utime + usage.ru_stime)),
        "rss_kib": usage.ru_maxrss,
        "passed": b"test result: ok. 1 passed; 0 failed;" in log.read_bytes(),
        "log": d.sha(log),
    }


def register(binary, cpu, sampler, fresh):
    source, worker = d.identity()
    actual = d.sha(binary)
    compiler = worker["rustc"]
    build = None
    if fresh:
        receipt = d.load(binary.parent / "build.json")
        d.check(
            receipt["binary"] == actual
            and receipt["source"] == source
            and receipt["checked"],
            "use a checked build for a fresh run",
        )
        compiler = receipt["rustc"]
        build = d.digest(d.canonical(receipt))
    else:
        d.check(
            not (d.HERE / "records.sha256").exists(), "already registered, use --fresh"
        )
        d.check(actual == worker["binary"], "wrong original binary")
    d.check(
        {cpu, sampler} <= os.sched_getaffinity(0) and core(cpu) != core(sampler),
        "CPU placement",
    )
    libs = runtime.libraries()
    before = runtime.idle()
    board = monitor.board()
    d.check(fresh or board == worker["board"], "registered board changed")
    claim = {
        "build": build,
        "timeout_s": runtime.TIMEOUT,
        "environment": runtime.ENV,
        "libraries": libs,
        "before": before,
        "source": source,
        "binary": actual,
        "compiler": compiler,
        "fresh": fresh,
        "features": worker["features_sha256"],
        "board": board,
        "plan": d.digest(d.canonical(d.plan())),
        "cpu": [cpu, *core(cpu)],
        "sampler": [sampler, *core(sampler)],
        "utc_ns": time.time_ns(),
        "start": time.monotonic_ns(),
    }
    runtime.verify(claim, worker, fresh, binary.parent)
    return claim


def collect(binary, inputs, out, cpu, sampler, fresh):
    t0 = time.monotonic_ns()
    panel = d.features(inputs)
    preparation = time.monotonic_ns() - t0
    claim = register(binary, cpu, sampler, fresh)
    out.mkdir(parents=True)
    d.save(out / "claim.json", claim)
    if fresh:
        d.write(out / "build.json", (binary.parent / "build.json").read_bytes())
    jobs = d.jobs()
    d.save(out / "jobs.json", jobs)
    status = {"complete": False, "features_ns": preparation, "runs": [], "samples": []}
    try:
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            t0 = time.monotonic_ns()
            features = tmp / "features.f32"
            d.write(features, panel)
            status["write_ns"] = time.monotonic_ns() - t0
            with sampling(sampler, status):
                for i, spec in enumerate(jobs):
                    job = tmp / f"{i:02}"
                    job.mkdir()
                    d.save(
                        job / "job.json",
                        {
                            **spec,
                            "weights": str(inputs / spec["weights"]),
                            "features": str(features),
                        },
                    )
                    result = job / "results.json"
                    try:
                        stats = run(binary, cpu, job)
                        status["runs"].append(stats)
                        d.check(
                            stats["exit"] == 0 and stats["passed"] and result.is_file(),
                            f"failed worker {i}",
                        )
                    except BaseException as exc:
                        status["failure"] = {"job": i, "error": type(exc).__name__}
                        log = job / "stdout"
                        if log.is_file():
                            text = log.read_text(errors="replace")
                            for source in (
                                tmp,
                                inputs,
                                binary.parent,
                                d.ROOT,
                                Path.home(),
                            ):
                                text = text.replace(str(source), "<folder>")
                            d.write(out / "failure.txt", text.encode())
                        raise
                    finally:
                        if result.is_file():
                            d.write(out / f"{i:02}.json", result.read_bytes())
            d.check(d.sha(features) == claim["features"], "changed temporary panel")
        d.check(
            d.identity()[0] == claim["source"] and d.sha(binary) == claim["binary"],
            "sources or worker changed",
        )
        for name in d.NAMES:
            d.check(
                d.sha(inputs / name) == d.forward.source.FILES[name], "input changed"
            )
        status["after"] = runtime.idle()
        runtime.exclusive(status["after"])
        d.check(runtime.libraries() == claim["libraries"], "library change")
        status["complete"] = True
    except BaseException as exc:
        status.setdefault("failure", {"error": type(exc).__name__})
        if "after" not in status:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                status["after"] = runtime.idle()
        raise
    finally:
        d.save(out / "status.json", status)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("worker", "input", "records"):
        cli.add_argument("--" + name, required=True, type=Path)
    for name in ("cpu", "sampler"):
        cli.add_argument("--" + name, required=True, type=int)
    cli.add_argument("--fresh", action="store_true")
    args = cli.parse_args()
    signal.signal(signal.SIGTERM, terminate)
    collect(
        args.worker.absolute(),
        args.input.absolute(),
        args.records.absolute(),
        args.cpu,
        args.sampler,
        args.fresh,
    )
