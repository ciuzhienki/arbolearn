# usage: python3 -BS run.py --records DIR [--keys DIR]
"""Collect fresh panels. Development must validate before the next seed is opened."""

import argparse
import gzip
import json
import os
import platform
import resource
import subprocess
import tempfile
import time
from pathlib import Path

from audit import check, choose
from design import HERE, PANELS, cases, digest, require, reveal, sources

FLAGS = [
    "--edition=2024",
    "-Copt-level=3",
    "-Ccodegen-units=1",
    "-Cstrip=symbols",
    "-Dwarnings",
]
SYNC = "One synchronous CPU worker. Wall, parent CPU, and child CPU in ns. Shared Linux host."


def stamp():
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (
        time.perf_counter_ns(),
        time.process_time_ns(),
        round(1e9 * (child.ru_utime + child.ru_stime)),
    )


def cost(start):
    return [e - s for s, e in zip(start, stamp(), strict=True)]


def collect(folder, keys):
    source = sources()
    folder.mkdir(parents=True, exist_ok=True)
    require(not any(folder.iterdir()), "records directory must be empty")
    cpu = next(
        row.split(":", 1)[1].strip()
        for row in Path("/proc/cpuinfo").read_text().splitlines()
        if row.startswith(("model name", "Hardware", "Processor"))
    )
    info = {
        "arch": platform.machine(),
        "cpu": cpu,
        "kernel": platform.release(),
        "python": platform.python_version(),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "source": source,
        "flags": FLAGS,
        "sync": SYNC,
        "nice": os.nice(0),
        "allowed_cpus": len(os.sched_getaffinity(0)),
        "load": os.getloadavg()[0],
        "panels": {},
    }
    start = stamp()
    with tempfile.TemporaryDirectory(dir=folder.parent) as work:
        exe = Path(work) / "worker"
        mark = stamp()
        subprocess.run(["rustc", *FLAGS, "worker.rs", "-o", exe], cwd=HERE, check=True)
        info.update(build=cost(mark), worker=digest(exe.read_bytes()))
        selection = None
        lock = folder / "selected.tsv"
        for name in PANELS:
            require(
                sources() == source and digest(exe.read_bytes()) == info["worker"],
                "modified input",
            )
            if name == "screen":
                require(
                    digest(lock.read_bytes()) == info["selected"], "selection changed"
                )
                if (HERE / "selected.tsv").exists():
                    require(
                        lock.read_bytes() == (HERE / "selected.tsv").read_bytes(),
                        "new selection",
                    )
            mark = stamp()
            requests = cases(reveal(name, keys), name, selection)
            data = b"".join(x.encode() for x in requests)
            panel = {"prepare": cost(mark), "inputs": digest(data)}
            mark = stamp()
            raw = subprocess.check_output([exe], input=data)
            panel["train"] = cost(mark)
            mark = stamp()
            (folder / f"{name}.gz").write_bytes(
                gzip.compress(raw, compresslevel=3, mtime=0)
            )
            panel["pack"] = cost(mark)
            mark = stamp()
            fits, payload = check(requests, raw)
            panel.update(payload=payload, fits=len(fits))
            if name == "develop":
                selection, _, text, _ = choose(fits)
                lock.write_text(text)
                info["selected"] = digest(lock.read_bytes())
            panel["check"] = cost(mark)
            info["panels"][name] = panel
            info["elapsed"] = cost(start)
            require(sources() == source, "finish source")
            (folder / "environment.json").write_text(
                json.dumps(info, sort_keys=True, indent=2) + "\n"
            )
            print(name, len(fits), panel["train"], panel["check"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        usage="python3 -BS run.py --records DIR [--keys DIR]", description=__doc__
    )
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--keys", type=Path, default=HERE)
    args = p.parse_args()
    collect(args.records.resolve(), args.keys.resolve())
