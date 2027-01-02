"""Collect the four committed panels without inspecting blind outcomes."""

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

import phase_data as p
from build import FLAGS, compile_worker
from phase_data import HERE, collect, digest, require


def panel(folder, worker, name, root, index):
    start = time.perf_counter()
    body = folder / f"{name}.bin.gz"
    ticks = folder / f"{name}.time.gz"
    checksum = hashlib.sha256()
    info = {}

    def execute(job):
        proc = subprocess.run(
            [worker, *map(str, job.args(index))], capture_output=True, check=True
        )
        require(
            proc.stdout.startswith(p.header(job, index)), "worker or control mismatch"
        )
        table, batch, *ns = map(int, proc.stderr.split())
        return proc.stdout, table, batch, p.TIMING.pack(*ns)

    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool,
        body.open("xb") as a,
        ticks.open("xb") as b,
        gzip.GzipFile(
            fileobj=a, filename="", mode="wb", compresslevel=3, mtime=0
        ) as data,
        gzip.GzipFile(
            fileobj=b, filename="", mode="wb", compresslevel=3, mtime=0
        ) as cost,
    ):
        for payload, table, batch, timing in pool.map(execute, p.jobs(name, root)):
            for key, n in (("table_bytes", table), ("batch_bytes", batch)):
                require(info.setdefault(key, n) == n, "worker layout")
            checksum.update(payload)
            data.write(payload)
            cost.write(timing)
    info.update(
        seconds=time.perf_counter() - start,
        body_sha256=digest(body),
        time_sha256=digest(ticks),
        payload_sha256=checksum.hexdigest(),
    )
    print(
        f"{name} complete in {info['seconds']:.3f} s, payload {info['payload_sha256']}",
        flush=True,
    )
    return info


def collect_all(folder):
    folder.mkdir(exist_ok=True, parents=True)
    require(not any(folder.iterdir()), "use an empty folder")
    roots = p.roots()
    env = {
        "arch": platform.machine(),
        "processor": collect.processor(),
        "system": platform.system(),
        "python": platform.python_version(),
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "workers": 2,
        "flags": FLAGS,
        "source_sha256": p.fingerprint(),
        "seeds_sha256": digest(HERE / "seeds.tsv"),
        "contention": "Shared CPU with simultaneous work. Timings are descriptive.",
        "synchronization": "Fit processes joined in seed order. Panels run sequentially.",
        "panels": {},
    }
    print(f"Source {env['source_sha256']}, roots {env['seeds_sha256']}", flush=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        worker = Path(tmp) / "worker"
        compile_worker(worker)
        controls = {}
        lock = folder / "selected.tsv"
        for name, root in roots.items():
            require(
                p.fingerprint() == env["source_sha256"]
                and digest(HERE / "seeds.tsv") == env["seeds_sha256"],
                "input drift",
            )
            if name != "development":
                require(digest(lock) == env["fixed_sha256"], "selection drift")
            env["panels"][name] = panel(folder, worker, name, root, p.anchors(controls))
            if name == "development":
                start = time.perf_counter()
                controls, _ = p.tune(p.read(folder, name, root, {}))
                with lock.open("x") as stream:
                    stream.write(p.lock(controls))
                env.update(
                    control_seconds=time.perf_counter() - start,
                    fixed_sha256=digest(lock),
                )
                print(f"Fixed choices {env['fixed_sha256']}", flush=True)
            if name == "validation":
                start = time.perf_counter()
                count = sum(1 for _ in p.read(folder, name, root, p.anchors(controls)))
                require(count == 4 * p.PANELS[name], "validation completeness")
                env["validation_seconds"] = time.perf_counter() - start
                print("Observed validation checks passed.", flush=True)
    require(
        p.fingerprint() == env["source_sha256"]
        and digest(HERE / "seeds.tsv") == env["seeds_sha256"]
        and digest(lock) == env["fixed_sha256"],
        "final input drift",
    )
    with (folder / "environment.json").open("x") as f:
        f.write(json.dumps(env, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    collect_all(parser.parse_args().records.resolve())
