"""Sample a single active CUDA context. All timers use a common monotonic clock."""

import subprocess
from array import array
from contextlib import contextmanager
from hashlib import sha256
from threading import Thread
from time import perf_counter_ns as clock

from engine import Batch
from plan import GROUP, SAMPLES, endpoints, require
from runtime import submit


@contextmanager
def telemetry(path):
    fields = (
        "driver_version,utilization.gpu,utilization.memory,memory.used,"
        "temperature.gpu,clocks.current.sm,clocks.current.memory,power.draw"
    )
    args = [
        "nvidia-smi",
        "--id=0",
        "--query-gpu=" + fields,
        "--format=csv,noheader,nounits",
        "--loop-ms=200",
    ]
    errors = []
    with (
        path.open("x", buffering=1) as file,
        subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            text=True,
        ) as proc,
    ):

        def read():
            try:
                print("received_ns," + fields, file=file)
                for line in proc.stdout:
                    print(clock(), line.strip(), sep=",", file=file)
            except (OSError, ValueError) as error:
                errors.append(error)

        reader = Thread(target=read)
        reader.start()
        try:
            yield
            require(proc.poll() is None, "telemetry stopped early")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            reader.join()
        if errors:
            raise errors[0]


def complete(gpu, commands):
    submit(commands)
    gpu.sync()


def times(gpu, commands, reset, capture):
    # A skipped call must not inherit a valid output from a previous phase.
    reset()
    begin = clock()
    complete(gpu, commands)
    warm = clock() - begin
    initial = capture()
    reset()
    wall = []
    measured = clock()
    for _ in range(SAMPLES):
        start = clock()
        complete(gpu, commands)
        wall.append(clock() - start)
    finish = clock()
    require(capture() == initial, "wall result changed")
    reset()
    start = clock()
    gpu.stamp(0)
    for _ in range(GROUP):
        submit(commands)
    gpu.stamp(1)
    gpu.sync()
    end = clock()
    return {
        "start_ns": begin,
        "end_ns": end,
        "warm_ns": [warm],
        "measured_ns": measured,
        "finish_ns": finish,
        "events_ns": start,
        "warm_digest": initial,
        "wall_ns": wall,
        "group_ns": end - start,
        "event_ns": gpu.elapsed(),
    }


def measure(gpu, h, b, page, cycle, spec, rows, tail):
    meta = {"before": gpu.memory()}
    start = clock()
    with Batch(gpu, h, b, spec) as batch:
        batch.setup(rows, tail)
        meta.update(batch.footprint())
        meta["setup_ns"] = clock() - start
        meta["allocated"] = gpu.memory()
        # Make both native and chronological inputs live before all timers.
        start = clock()
        complete(gpu, batch.upload + batch.pack)
        meta["stage_ns"] = clock() - start
        poison = array("d", [float("nan")]) * len(batch.output)
        clears = [
            batch.bind_copy(name, poison, upload=True)
            for name in (("out", "values") if spec.stride else ("out",))
        ]

        def reset():
            batch.output[:] = poison
            complete(gpu, clears)

        phases = {}
        for key in endpoints(page, cycle, spec):
            commands = {
                "resident": batch.solve,
                "chronological": batch.common,
                "host": batch.host,
            }[key]

            def capture(which=key):
                if which != "host":
                    complete(
                        gpu,
                        (batch.unpack if which == "resident" else []) + batch.download,
                    )
                return sha256(batch.output).hexdigest()

            record = times(gpu, commands, reset, capture)
            record["digest"] = capture()
            require(record["digest"] == record["warm_digest"], "event result changed")
            phases[key] = record
        require(len({r["digest"] for r in phases.values()}) == 1, "delivery mismatch")
        meta["completed"] = gpu.memory()
        output = batch.output
    meta["after"] = gpu.memory()
    return {
        "memory": meta,
        "times": phases,
        "shape": batch.shape,
        "schedule": [spec.stride, spec.rounds, spec.start],
    }, output
