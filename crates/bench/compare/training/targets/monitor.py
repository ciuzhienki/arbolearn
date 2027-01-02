"""Check utilization without relying on permission to list other processes."""

import contextlib
import os
import signal
import subprocess
import time


def command():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return ["nvidia-smi"]
    if not visible.isdigit():
        raise ValueError("select a single physical device by number")
    return ["nvidia-smi", "-i", visible]


def query(mode, fields):
    return subprocess.check_output(
        [*command(), f"--query-{mode}={fields}", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    ).strip()


def identity():
    name = query("gpu", "name,driver_version,memory.total")
    if len(name.splitlines()) != 1 or query("compute-apps", "pid"):
        raise RuntimeError("expected one visible free device")
    return name


def idle():
    name = identity()
    readings = []
    for _ in range(5):
        used, load = map(int, query("gpu", "memory.used,utilization.gpu").split(","))
        readings.append((used, load))
        time.sleep(0.3)
    if any(m > 512 or u > 5 for m, u in readings):
        raise RuntimeError(f"busy GPU (MiB, percent) {readings}")
    print("idle", name, readings, flush=True)
    return name


@contextlib.contextmanager
def sample(path):
    fields = "timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used"
    cmd = [
        *command(),
        "--query-gpu=" + fields,
        "--format=csv,noheader,nounits",
        "--loop-ms=500",
    ]
    with path.open("xb") as sensor:
        monitor = subprocess.Popen(cmd, stdout=sensor)
        try:
            yield
            if monitor.poll() is not None:
                raise RuntimeError("device monitor exited")
        finally:
            if monitor.poll() is None:
                monitor.send_signal(signal.SIGINT)
            try:
                monitor.wait(10)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()
    if path.stat().st_size == 0:
        raise RuntimeError("empty device samples")
