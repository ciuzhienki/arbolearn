"""Collect both development panels on one local worker without external data."""

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import pilot as p


def collect(folder):
    start = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    p.require(not any(folder.iterdir()), "nonempty destination")
    hardware = Path("/proc/cpuinfo")
    cpu = hardware.read_text().splitlines() if hardware.exists() else []
    info = {
        "arch": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "cpu": next(
            (s.split(":", 1)[1].strip() for s in cpu if s.startswith("model name")),
            platform.machine(),
        ),
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "flags": p.build.FLAGS,
        "source": p.source(),
        "workers": 1,
    }
    selected = {}
    lock = folder / "selected.tsv"
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp).resolve() / "worker"
        p.compile_worker(exe)
        info["prepare_s"] = time.perf_counter() - start
        for panel, root in p.roots().items():
            if panel == "screen":
                p.require(info["selection"] == p.digest(lock), "choices changed")
            p.require(info["source"] == p.source(), "source changed")
            launched = time.perf_counter()
            content = hashlib.sha256()
            jobs = 0
            with (
                (folder / (panel + ".gz")).open("xb") as fd,
                gzip.GzipFile(
                    "", mode="wb", fileobj=fd, mtime=0, compresslevel=3
                ) as out,
            ):
                for *_, packet in p.jobs(panel, root, selected):
                    job = subprocess.run(
                        [exe], input=packet, capture_output=True, check=True
                    )
                    p.require(job.stdout.startswith(packet), "packet mismatch")
                    out.write(job.stdout)
                    out.write(p.CLOCK.pack(*map(int, job.stderr.splitlines())))
                    content.update(job.stdout)
                    jobs += 1
            check = time.perf_counter()
            data, digest = p.decode(folder, panel, root, selected)
            p.require(digest == content.hexdigest(), "payload mismatch")
            if panel == "development":
                selected, table = p.tune(data)
                with lock.open("x") as f:
                    f.write(table)
                info["selection"] = p.digest(lock)
            info[panel] = {
                "collection_s": check - launched,
                "check_s": time.perf_counter() - check,
                "jobs": jobs,
                "payload": digest,
            }
            print(panel, info[panel], flush=True)
    p.require(
        info["source"] == p.source() and info["selection"] == p.digest(lock), "drift"
    )
    info["elapsed_s"] = time.perf_counter() - start
    (folder / "workflow.json").write_text(
        json.dumps(info, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    collect(parser.parse_args().records)
