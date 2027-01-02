"""Run the registered Othello sequence once on a reserved Linux accelerator."""

import argparse
import contextlib
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import schedule as s
import verify
from schedule import d

# isort: split
import runtime
from sessions import execute as runner


@contextlib.contextmanager
def preserve_error():
    primary = sys.exception()
    try:
        yield
    except OSError as secondary:
        if primary is None:
            raise
        primary.add_note(f"Failed to retain diagnostics ({type(secondary).__name__})")


def dispatch(work, root, out, cpu, status):
    binary = work / "worker"
    for i, job in enumerate(s.jobs()):
        folder = root / f"{i:02}"
        folder.mkdir()
        d.save(folder / "job.json", job)
        files = {"json": folder / "results.json", "f32": folder / "scores.f32"}
        try:
            stats = runner.run(binary, cpu, folder)
            status["runs"].append(stats)
            stats["after"] = runtime.idle()
            runtime.exclusive(stats["after"])
            d.check(
                stats["exit"] == 0 and all(f.is_file() for f in files.values()),
                f"worker {i} failed",
            )
            d.check(d.load(folder / "job.json") == job, "changed job")
        except BaseException as exc:
            status["failure"] = {"job": i, "type": type(exc).__name__}
            log = folder / "stdout"
            with preserve_error():
                if log.exists():
                    err = log.read_text(errors="replace")
                    for base in (root, work, d.ROOT, Path.home()):
                        err = err.replace(str(base), "<folder>")
                    d.write(out / "failure.txt", err.encode())
            raise
        finally:
            for kind, path in files.items():
                with preserve_error():
                    if path.is_file():
                        d.write(out / f"{i:02}.{kind}", path.read_bytes())


def register(work, out, claim):
    # Opening exclusively keeps the original build from silently starting
    # a second registered attempt by changing only the result directory.
    if not claim["fresh"]:
        d.save(work / "started.json", claim)
    d.save(out / "claim.json", claim)


def collect(work, inputs, out, cpu, sensor, fresh, key):
    d.check(fresh or not (s.HERE / "records.sha256").exists(), "already archived")
    identity = s.identity()
    build = d.load(work / "build.json")
    binary = work / "worker"
    d.check(d.sha(binary) == build["binary"], "changed worker")
    claim = {
        **identity,
        "build": d.digest(d.canonical(build)),
        "fresh": fresh,
        "cpu": runner.core(cpu),
        "sensor": runner.core(sensor),
        "environment": runtime.ENV,
        "libraries": runtime.libraries(),
        "timeout": runtime.TIMEOUT,
        "before": runtime.idle(),
        "board": runner.monitor.board(),
        "utc_ns": time.time_ns(),
        "start": time.monotonic_ns(),
    }
    s.verify(build, claim, fresh)
    out.mkdir(parents=True)
    register(work, out, claim)
    status = {"complete": False, "runs": [], "samples": []}
    try:
        d.save(out / "build.json", build)
        d.write(out / "seed.hex", key.read_bytes())
        start = time.monotonic_ns()
        seed = s.reveal((out / "seed.hex").read_text().removesuffix("\n"))
        roots = s.boards.encode(s.panel(seed))
        weights = s.weights(inputs)
        status["features_ns"] = time.monotonic_ns() - start
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start = time.monotonic_ns()
            d.write(root / "roots.txt", roots)
            d.write(root / "final.f32", weights)
            status["stage_ns"] = time.monotonic_ns() - start
            with runner.host.sampling(sensor, status):
                dispatch(work, root, out, cpu, status)
            d.check(
                (root / "roots.txt").read_bytes() == roots
                and s.weights(root) == weights,
                "changed shared inputs",
            )
        status["after"] = runtime.idle()
        runtime.exclusive(status["after"])
        d.check(
            s.identity() == identity
            and d.sha(binary) == build["binary"]
            and runtime.libraries() == claim["libraries"]
            and s.weights(inputs) == weights,
            "changed program or model",
        )
        status["stop"] = time.monotonic_ns()
        status["reproduction"] = verify.reproduce(out, binary, roots)
        status["complete"] = True
    except BaseException as exc:
        status.setdefault("failure", {"type": type(exc).__name__})
        if "after" not in status:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                status["after"] = runtime.idle()
        raise
    finally:
        status.setdefault("stop", time.monotonic_ns())
        with preserve_error():
            d.save(out / "status.json", status)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "input", "records", "key"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("cpu", "sensor"):
        cli.add_argument("--" + name, type=int, required=True)
    cli.add_argument("--fresh", action="store_true")
    opts = cli.parse_args()
    signal.signal(signal.SIGALRM, runner.host.terminate)
    signal.signal(signal.SIGTERM, runner.host.terminate)
    signal.signal(signal.SIGHUP, runner.host.terminate)
    collect(
        opts.work.resolve(),
        opts.input.resolve(),
        opts.records.absolute(),
        opts.cpu,
        opts.sensor,
        opts.fresh,
        opts.key,
    )
