"""Collect tuning data, lock the fixed policies, then generate a development screen."""

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import panel
import worker as w
from worker import digest, require


def run(exe, packet):
    job = subprocess.run([exe], input=packet, capture_output=True, check=True)
    require(job.stdout.startswith(packet), "worker request")
    clocks = w.clock(packet).pack(*map(int, job.stderr.splitlines()))
    return job.stdout, clocks


def collect(folder, workers):
    start = time.perf_counter()
    folder.mkdir(exist_ok=True, parents=True)
    require(
        not any(folder.iterdir()) and workers in (1, 2, 3),
        "use empty folder and one to three workers",
    )
    metadata = {
        "arch": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "workers": workers,
        "source": w.check_source(),
        "protocol": digest(w.HERE / "protocol.md"),
    }
    hardware = Path("/proc/cpuinfo")
    if hardware.is_file():
        metadata["cpu"] = next(
            (
                s.split(":", 1)[-1].strip()
                for s in hardware.read_text().splitlines()
                if s.startswith("model name")
            ),
            platform.machine(),
        )
    lock = folder / "selected.tsv"
    with (
        tempfile.TemporaryDirectory() as tmp,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        exe = Path(tmp).resolve() / "fit"
        w.compile_worker(exe)
        info = folder / "workflow.json"
        metadata["prepare_s"] = time.perf_counter() - start
        for name, root in w.roots().items():
            source = w.check_source()
            protocol = digest(w.HERE / "protocol.md")
            require(
                source == metadata["source"] and protocol == metadata["protocol"],
                "protocol drift",
            )
            if name == "screen":
                require(digest(lock) == metadata["selection"], "selection drift")
            launch = time.perf_counter()
            jobs = [packet for *_, packet in w.jobs(name, root, w.fixed())]
            payload = hashlib.sha256()
            path = folder / f"{name}.gz"
            with (
                path.open("xb") as fd,
                gzip.GzipFile(
                    "", mode="wb", fileobj=fd, mtime=0, compresslevel=5
                ) as out,
            ):
                for data, clocks in pool.map(lambda job: run(exe, job), jobs):
                    out.write(data)
                    out.write(clocks)
                    payload.update(data)
            check = time.perf_counter()
            scores, _, spent, sha = panel.decode(path, name, root)
            require(payload.hexdigest() == sha, "worker payload mismatch")
            if name == "tune":
                with lock.open("x") as f:
                    f.write(panel.tune(scores)[1])
                metadata["selection"] = digest(lock)
            metadata[name] = {
                "source": source,
                "protocol": protocol,
                "selection": metadata["selection"],
                "jobs": len(jobs),
                "payload": sha,
                "body": digest(path),
                "collect_s": check - launch,
                "check_s": time.perf_counter() - check,
                "spent": spent,
            }
            metadata["elapsed_s"] = time.perf_counter() - start
            info.write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")
            print(name, metadata[name], flush=True)
    require(
        metadata["source"] == w.check_source()
        and metadata["selection"] == digest(lock),
        "final drift",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    options = parser.parse_args()
    collect(options.records, options.workers)
