"""Generate paired training and probe records in seed order, then audit each panel before the next."""

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import decisions
import intake_data as d
import intake_details as details
import intake_results as results
from build_intake import FLAGS, prepare
from intake_data import digest, require, w


def execute(exe, job):
    row = subprocess.run([exe], input=job.packet(), capture_output=True, check=True)
    require(row.stdout.startswith(job.header()), "wrong trial")
    return row.stdout, d.CLOCK.pack(*map(int, row.stderr.split()))


def panel(folder, exe, name, root, workers):
    start = time.perf_counter()
    body = folder / f"{name}.bin.gz"
    clocks = folder / f"{name}.time.gz"
    payload = hashlib.sha256()
    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        body.open("xb") as a,
        clocks.open("xb") as b,
        gzip.GzipFile(
            filename="", fileobj=a, mode="wb", compresslevel=4, mtime=0
        ) as decisions_file,
        gzip.GzipFile(
            filename="", fileobj=b, mode="wb", compresslevel=4, mtime=0
        ) as times,
    ):
        for row, ns in pool.map(lambda job: execute(exe, job), d.jobs(name, root)):
            payload.update(row)
            decisions_file.write(row)
            times.write(ns)
    return {
        "seconds": time.perf_counter() - start,
        "body_sha256": digest(body),
        "time_sha256": digest(clocks),
        "payload_sha256": payload.hexdigest(),
    }


def process(folder, name, root, counter, fixed):
    measured = Counter()
    raw = d.read(folder, name, root, counter)
    data = decisions.conditions(raw, measured)
    if name == "development":
        result = decisions.tune(data)
    else:
        rows = [decisions.deploy(x, fixed) for x in data]
        result = results.summarize(rows, d.PANEL[name])
        if name == "screen":
            result["starts.tsv"] = details.tails(rows)
            result["standalone.tsv"] = details.standalone(fixed, decisions.choose)
    return result, measured


def collect(folder, workers=1):
    folder.mkdir(exist_ok=True, parents=True)
    require(not any(folder.iterdir()), "use an empty directory")
    roots = d.roots()
    info = {
        "source_sha256": d.source(),
        "seeds_sha256": digest(d.HERE / "seeds.tsv"),
        "workers": workers,
        "arch": platform.machine(),
        "processor": w.prior.collect.processor(),
        "python": platform.python_version(),
        "system": platform.system(),
        "flags": FLAGS,
        "contention": "Shared CPU. Timing is descriptive.",
        "sync": "Join each panel in law order, audit every record, then continue.",
        "panels": {},
    }
    lock = folder / "selected.tsv"
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        root, receipt = prepare(Path(tmp))
        exe, counter = root / "worker", root / "counts"
        info.update(
            build_s=receipt["build_s"],
            rustc=receipt["compiler"],
            staged=receipt.get("sha", {}),
        )
        fixed = {}
        for name, root in roots.items():
            require(d.source() == info["source_sha256"], "inputs changed")
            if fixed:
                require(digest(lock) == info["selected_sha256"], "tuning changed")
            item = panel(folder, exe, name, root, workers)
            start = time.perf_counter()
            result, measured = process(folder, name, root, counter, fixed)
            results.clocks(folder, name)
            if name == "development":
                fixed, table = result
                lock.write_text(table)
                info["selected_sha256"] = digest(lock)
            item.update(measured)
            item["checks_s"] = time.perf_counter() - start
            info["panels"][name] = item
            print(
                name,
                item["payload_sha256"],
                f"{item['seconds']:.3f}s + {item['checks_s']:.3f}s",
                flush=True,
            )
    require(
        d.source() == info["source_sha256"] and digest(lock) == info["selected_sha256"],
        "final drift",
    )
    (folder / "environment.json").write_text(
        json.dumps(info, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    collect(args.records, args.workers)
