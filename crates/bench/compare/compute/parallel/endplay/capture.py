"""Time individual endgame requests and record the complete worker transcript."""

import contextlib
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from . import parse, plan
    from .training import forward, source
else:
    import parse
    import plan
    from training import forward, source

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from waves import monitor

require = source.require


def write(path, contents):
    with path.open("xb") as f:
        f.write(contents)


def save(path, obj):
    write(path, source.compact(obj) + b"\n")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def positions(path):
    return [tuple(map(int, line.split())) for line in path.read_bytes().splitlines()]


def collect(worker, weights, backend, boards, requests, out, labels=None):
    require(backend in ("fixture", "cpu", "winograd", "cuda"), "model name")
    require(os.environ.get("RAYON_NUM_THREADS") == "1", "set RAYON_NUM_THREADS=1")
    require(len({r.key for r in requests}) == len(requests) > 0, "command collision")
    out.mkdir(parents=True, exist_ok=False)
    cmds = [r.command for r in requests]
    write(out / "commands.txt", ("\n".join(cmds) + "\n").encode("ascii"))
    meta = {
        "backend": backend,
        "binary": sha(worker),
        "input": sha(boards),
        "model": None if backend == "fixture" else sha(weights),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
    }
    require(len(meta["cpu_affinity"]) == 1, "pin the collector to one CPU")
    gpu = backend in ("winograd", "cuda")
    if gpu:
        meta["board"] = monitor.board()
        meta["before"] = subprocess.check_output(
            monitor.query(monitor.FIELDS), text=True
        ).strip()
    stdout = out / "transcript.tsv"
    cmd = [
        "/usr/bin/time",
        "-f",
        "%U %S %M",
        "-o",
        out / "cpu.txt",
        worker,
        backend,
        "-" if backend == "fixture" else weights,
        boards,
    ]
    with (
        stdout.open("xb") as result,
        (out / "stderr.txt").open("xb") as errors,
        (out / "sensor.txt").open("xb")
        if gpu
        else contextlib.nullcontext() as warnings,
        (out / "board.csv").open("xb")
        if gpu
        else contextlib.nullcontext() as telemetry,
    ):
        sensor = None
        if gpu:
            sensor = subprocess.Popen(
                [*monitor.query(monitor.FIELDS), "-lms", "100"],
                stdout=telemetry,
                stderr=warnings,
            )
        try:
            meta["start_ns"] = time.time_ns()
            start = time.monotonic_ns()
            proc = subprocess.run(
                cmd,
                input=(out / "commands.txt").read_bytes(),
                stdout=result,
                stderr=errors,
                check=False,
            )
            meta["elapsed_ns"] = time.monotonic_ns() - start
            meta["code"] = proc.returncode
        finally:
            if sensor is not None:
                sensor.terminate()
                try:
                    sensor.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    sensor.kill()
                    sensor.wait()
                    raise
                meta["sensor_code"] = sensor.returncode
    save(out / "run.json", meta)
    if gpu:
        if not (out / "sensor.txt").stat().st_size:
            (out / "sensor.txt").unlink()
        require(sensor.returncode in (-15, 0), "GPU telemetry failed")
        require((out / "board.csv").stat().st_size > 0, "no device samples")
    proc.check_returncode()
    require(not (out / "stderr.txt").stat().st_size, "unexpected worker diagnostics")
    (out / "stderr.txt").unlink()
    return parse.read(stdout, positions(boards), cmds, labels)


def assess(inputs, folder, expected):
    raw = (folder / "transcript.tsv").read_bytes()
    scores = b"".join(
        line for line in raw.splitlines(keepends=True) if line.startswith(b"X\t")
    )
    _, replies = parse.read(
        folder / "transcript.tsv",
        positions(inputs / "development.txt"),
        [r.command for r in plan.forward()],
    )
    require(len(replies) == 1, "one check request")
    return forward.errors(expected, forward.decode(scores))


def check(worker, inputs, folder):
    for name, digest in source.FILES.items():
        require(sha(inputs / name) == digest, "frozen network or panel changed")
    folder.mkdir(parents=True, exist_ok=False)
    expected = forward.reference(inputs)
    errors = {}
    for backend in ("cpu", "winograd", "cuda"):
        try:
            collect(
                worker,
                inputs / "final.f32",
                backend,
                inputs / "development.txt",
                plan.forward(),
                folder / backend,
            )
        except (subprocess.CalledProcessError, ValueError):
            if backend != "winograd":
                raise
            errors[backend] = "unavailable"
            continue
        diff = assess(inputs, folder / backend, expected)
        errors[backend] = list(diff)
        if max(diff) < forward.LIMIT:
            if backend != "cpu":
                save(folder / "forward.json", {"backend": backend, "errors": errors})
                return backend
        elif backend != "winograd":
            raise ValueError(f"forward check failed on {backend}: {diff}")
    raise ValueError("no valid CUDA engine")


def observe(folder, boards, requests, labels=None):
    commands = [r.command for r in requests]
    require(
        (folder / "commands.txt").read_bytes()
        == ("\n".join(commands) + "\n").encode("ascii"),
        "command schedule differs",
    )
    return parse.read(folder / "transcript.tsv", positions(boards), commands, labels)


def read_json(path):
    data = path.read_bytes()
    value = json.loads(data)
    require(data == source.compact(value) + b"\n", f"noncanonical JSON in {path}")
    return value
