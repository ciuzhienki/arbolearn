"""Collect independent development and screening trajectories from scratch."""

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import memory as m
from review import tune


def execute(worker, packet):
    result = subprocess.run([worker], input=packet, capture_output=True, check=True)
    m.require(result.stdout.startswith(packet), "bad worker header")
    return result.stdout, m.CLOCK.pack(*map(int, result.stderr.splitlines()))


def collect(folder):
    start = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    m.require(not any(folder.iterdir()), "nonempty destination")
    cpu = Path("/proc/cpuinfo")
    names = cpu.read_text().splitlines() if cpu.exists() else []
    metadata = {
        "source": m.source(),
        "system": platform.system(),
        "arch": platform.machine(),
        "cpu": next(
            (s.split(":", 1)[1].strip() for s in names if s.startswith("model name")),
            platform.machine(),
        ),
        "python": platform.python_version(),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "flags": m.build.FLAGS,
        "workers": 2,
    }
    choices = folder / "selected.tsv"
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        worker = Path(tmp).resolve() / "worker"
        m.compile_worker(worker)
        metadata["build_s"] = time.perf_counter() - start
        for panel, root in m.roots().items():
            m.require(m.source() == metadata["source"], "source changed")
            if panel == "screen":
                m.require(
                    m.digest(choices) == metadata["selection"], "selection changed"
                )
            collect_start = time.perf_counter()
            payload = hashlib.sha256()
            with (
                concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool,
                (folder / (panel + ".gz")).open("xb") as raw,
                gzip.GzipFile(
                    "", mode="wb", fileobj=raw, mtime=0, compresslevel=3
                ) as f,
            ):
                inputs = (packet for _, _, packet in m.jobs(panel, root))
                for data, ticks in pool.map(lambda p: execute(worker, p), inputs):
                    payload.update(data)
                    f.write(data)
                    f.write(ticks)
            check_start = time.perf_counter()
            values, _, _, body = m.decode(folder, panel, root)
            m.require(body == payload.hexdigest(), "payload mismatch")
            if panel == "development":
                _, selected = tune(values)
                choices.write_text(selected)
                metadata["selection"] = m.digest(choices)
            metadata[panel] = {
                "collection_s": check_start - collect_start,
                "check_s": time.perf_counter() - check_start,
                "payload": body,
            }
            print(panel, metadata[panel], flush=True)
    m.require(
        m.source() == metadata["source"] and m.digest(choices) == metadata["selection"],
        "drift",
    )
    metadata["elapsed_s"] = time.perf_counter() - start
    (folder / "environment.json").write_text(
        json.dumps(metadata, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    collect(parser.parse_args().records)
