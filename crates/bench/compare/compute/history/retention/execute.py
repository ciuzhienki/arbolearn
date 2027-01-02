"""Run one panel from fixed size requests and a precompiled worker."""

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import platform
import struct
import subprocess
import time
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        result = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            result.update(block)
        return result.hexdigest()


def run(exe, packet):
    if len(packet) != 105 or packet[:4] != b"RTN1" or max(packet[45:]) > 1:
        raise ValueError("invalid request")
    p = subprocess.run([exe], input=packet, capture_output=True, check=True)
    count = sum(packet[45:])
    if len(p.stdout) != 147 + 480 * count + 192 or not p.stdout.startswith(packet):
        raise ValueError("worker output")
    return p.stdout, struct.pack(
        f"<{6 + 32 * count}Q", *map(int, p.stderr.splitlines())
    )


def execute(exe, request, path, workers):
    start = time.perf_counter()
    raw = request.read_bytes()
    if not raw or len(raw) % 105 or workers not in range(1, 5):
        raise ValueError("invalid panel or worker count")
    cpu = Path("/proc/cpuinfo")
    names = cpu.read_text().splitlines() if cpu.exists() else []
    payload = hashlib.sha256()
    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool,
        path.open("xb") as out,
        gzip.GzipFile("", mode="wb", fileobj=out, mtime=0, compresslevel=3) as f,
    ):
        packets = (raw[i : i + 105] for i in range(0, len(raw), 105))
        for data, clocks in pool.map(lambda packet: run(exe, packet), packets):
            payload.update(data)
            f.write(data)
            f.write(clocks)
    meta = {
        "system": platform.system(),
        "arch": platform.machine(),
        "cpu": next(
            (s.split(":", 1)[1].strip() for s in names if s.startswith("model name")),
            platform.machine(),
        ),
        "python": platform.python_version(),
        "workers": workers,
        "jobs": len(raw) // 105,
        "request": digest(request),
        "binary": digest(exe),
        "body": digest(path),
        "payload": payload.hexdigest(),
        "elapsed_s": time.perf_counter() - start,
    }
    with path.with_suffix(".json").open("x") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.write("\n")
    print(meta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("development", "validation", "a", "b"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    execute(
        Path("worker").resolve(),
        Path(args.panel + ".req"),
        Path(args.panel + ".gz"),
        args.workers,
    )
