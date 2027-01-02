# usage: fit.py --records DIR [--seeds FILE]
"""Fit all masks from fresh simulations and freeze controls before validation."""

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

import blend as m
import gate
from blend import digest, e, require
from screen import collect


def panel(folder, worker, name, root, controls):
    start = time.perf_counter()
    path = folder / f"{name}.bin.gz"
    checksum = hashlib.sha256()
    info = {"ns": {}, "started": [], "finished": []}

    def execute(pair):
        index, job = pair
        info["started"].append(index)
        proc = subprocess.run(
            [worker, *map(str, job.args(controls))], capture_output=True, check=True
        )
        info["finished"].append(index)
        require(proc.stdout.startswith(job.header(controls)), "wrong worker header")
        return job.group(), proc.stdout, iter(map(int, proc.stderr.split()))

    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=e.WORKERS) as pool,
        path.open("xb") as stream,
        gzip.GzipFile(
            fileobj=stream, filename="", mode="wb", compresslevel=3, mtime=0
        ) as out,
    ):
        for group, payload, times in pool.map(execute, enumerate(m.jobs(name, root))):
            n = next(times)
            require(info.setdefault("table_bytes", n) == n, "record layout")
            if group not in info["ns"]:
                info["ns"][group] = {t: dict.fromkeys(m.TIMERS, 0) for t in m.BUDGETS}
            for row in info["ns"][group].values():
                for k in m.TIMERS:
                    row[k] += next(times)
            require(next(times, None) is None, "excess timing data")
            checksum.update(payload)
            out.write(payload)
    info.update(
        seconds=time.perf_counter() - start,
        payload=checksum.hexdigest(),
        sha256=digest(path),
    )
    print(f"{name} completed in {info['seconds']:.3f} seconds.", flush=True)
    return info


def run(folder, seeds):
    folder.mkdir(exist_ok=True, parents=True)
    require(not any(folder.iterdir()), "need an empty records folder")
    roots = m.roots(seeds)
    env = {
        "arch": platform.machine(),
        "system": platform.system(),
        "processor": collect.processor(),
        "jobs": e.WORKERS,
        "python": platform.python_version(),
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "flags": collect.FLAGS,
        "source": m.source(),
        "seeds": digest(seeds),
        "synchronization": "Ordered collection with a worker join at each panel boundary.",
        "contention": "Host shared during component and total timings.",
        "panels": {},
        "stages": {k: {} for k in (*m.DEV, "validation")},
    }

    def save():
        pending = folder / "environment.next"
        with pending.open("x") as out:
            out.write(json.dumps(env, sort_keys=True, separators=(",", ":")) + "\n")
        pending.replace(folder / "environment.json")

    controls = {}
    lock = folder / "selected.tsv"
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        worker = Path(tmp).resolve() / "worker"
        subprocess.run(
            ["rustc", *collect.FLAGS, "worker.rs", "-o", worker], cwd=m.HERE, check=True
        )
        for name, root in roots.items():
            require(m.source() == env["source"], "source drift")
            if name not in m.DEV:
                require(digest(lock) == env["controls"], "changed controls")
            if name in m.BLIND:
                require(env["labels"] == digest(folder / "probes.bin"), "probe drift")
            env["panels"][name] = panel(folder, worker, name, root, controls)
            save()
            if name == "d2":
                start = time.perf_counter()
                controls, _ = gate.develop(folder, roots, True, env["stages"])
                with lock.open("x") as out:
                    out.write(gate.lock(controls))
                env.update(
                    control_seconds=time.perf_counter() - start, controls=digest(lock)
                )
                print(f"Control digest {env['controls']}", flush=True)
                save()
            elif name == "validation":
                start = time.perf_counter()
                gate.validate(folder, roots, controls, True, env["stages"])
                env["labels"] = digest(folder / "probes.bin")
                env["validation_seconds"] = time.perf_counter() - start
                save()
                print("Validation replay complete.", flush=True)
    require(m.source() == env["source"] and digest(seeds) == env["seeds"], "drift")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(usage="fit.py --records DIR [--seeds FILE]")
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--seeds", type=Path, default=m.HERE / "seeds.tsv")
    args = cli.parse_args()
    try:
        run(args.records, args.seeds)
    except (ValueError, OSError, subprocess.CalledProcessError) as err:
        cli.error(str(err))
