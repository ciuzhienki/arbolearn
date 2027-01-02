# usage: python3 -BS collect.py BUILD PANEL --seeds FILE --records DIR [--cpus I J]
"""Run one complete CPU panel. Write measurements only after successful checks."""

import argparse
import hashlib
import json
import lzma
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

PANELS = {"develop": (0, 2), "validation": (2, 6), "a": (6, 22), "b": (22, 38)}
TEST = "dqn::plan::cpu::decision::compute::profile::panel"
USAGE = "python3 -BS collect.py BUILD PANEL --seeds FILE --records DIR [--cpus I J]"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu_info(cpus):
    available = sorted(os.sched_getaffinity(0))
    root = Path("/sys/devices/system/cpu")

    def attr(index, name):
        entry = root / f"cpu{index}" / name
        return entry.read_text().strip() if entry.is_file() else "unknown"

    def core(index):
        return attr(index, "topology/thread_siblings_list")

    if not cpus:
        cpus = available[:2]
        for other in available[1:]:
            if core(other) != core(cpus[0]):
                cpus[1] = other
                break
    if len(set(cpus)) != 2 or not set(cpus) <= set(available):
        raise ValueError("choose two distinct available CPUs")
    os.sched_setaffinity(0, cpus)
    if os.sched_getaffinity(0) != set(cpus):
        raise ValueError("affinity mismatch")
    info = {}
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if ":" in line:
            name, value = line.split(":", 1)
            info.setdefault(name.strip(), value.strip())
    processor = info.get("model name")
    if not processor:
        # Some Linux ARM images expose only the implementer and part number.
        processor = f"implementer {info['CPU implementer']} part {info['CPU part']}"
    return {
        "arch": platform.machine(),
        "cpu": processor,
        "affinity": cpus,
        "separate_cores": None
        if "unknown" in map(core, cpus)
        else core(cpus[0]) != core(cpus[1]),
        "governor": [attr(i, "cpufreq/scaling_governor") for i in cpus],
    }


def load():
    pressure = Path("/proc/pressure/cpu")
    some = None
    if pressure.is_file():
        line = pressure.read_text().splitlines()[0].split()
        some = float(line[1].split("=")[1])
    return {"load": list(os.getloadavg()), "pressure_10s": some}


def register(folder, host, config, panel):
    arch = host["arch"]
    phases = tuple(PANELS)
    for phase in phases[: phases.index(panel)]:
        with lzma.open(folder / f"{arch}-{phase}.jsonl.xz", "rb") as source:
            row = json.loads(source.readline())
        if row["panel"] != phase or row["build"] != config or row["host"] != host:
            raise ValueError("panel metadata changed")
    history = folder.parent / f"{folder.name}-attempts"
    history.mkdir(exist_ok=True)
    with (history / f"{arch}-{panel}.json").open("x") as attempt:
        json.dump({"host": host, "build": config, "panel": panel}, attempt)
        attempt.flush()
        os.fsync(attempt.fileno())


def collect(args):
    build = args.build.resolve()
    binary = build / "system-runner"
    config = json.loads((build / "build.json").read_bytes())
    if config["binary"] != digest(binary) or config["collector"] != digest(
        Path(__file__)
    ):
        raise ValueError("changed binary or collector")
    if config["seeds"] != digest(args.seeds):
        raise ValueError("seed commitment mismatch")
    seeds = list(map(int, args.seeds.read_text().splitlines()))
    if (
        len(seeds) != 38
        or len(set(seeds)) != 38
        or not all(10**7 <= s < 10**9 for s in seeds)
    ):
        raise ValueError("incorrect seed list")
    host = cpu_info(args.cpus)
    if host["arch"] != config["arch"]:
        raise ValueError("wrong host for binary")
    low, high = PANELS[args.panel]
    folder = args.records.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{host['arch']}-{args.panel}.jsonl.xz"
    if output.exists():
        raise FileExistsError(output)
    register(folder, host, config, args.panel)
    work = Path(tempfile.mkdtemp(prefix="restart-", dir=folder.parent))
    request = {"seeds": seeds[low:high], "warmup": seeds[0]}
    (work / "panel.json").write_text(json.dumps(request))
    run = [binary, "--ignored", "--exact", TEST, "--test-threads=1"]
    before = load()
    begin = time.perf_counter_ns()
    with (work / "process.log").open("xb") as log:
        result = subprocess.run(
            run,
            cwd=work,
            env={
                **os.environ,
                "RAYON_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            },
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.perf_counter_ns() - begin
    after = load()
    if result.returncode:
        raise RuntimeError(f"panel failed, partial results retained in {work.name}")
    payload = (work / "rows.jsonl").read_bytes()
    if len(payload.splitlines()) != (high - low) * 8:
        raise ValueError(f"incomplete panel in {work.name}")
    for line in payload.splitlines():
        if json.loads(line).get("kind") not in ("fit", "collect"):
            raise ValueError("unexpected row")
    header = {
        "version": 2,
        "before": before,
        "after": after,
        "build": config,
        "host": host,
        "panel": args.panel,
        "elapsed_ns": elapsed,
    }
    archive = lzma.compress(
        json.dumps(header, sort_keys=True).encode() + b"\n" + payload
    )
    with output.open("xb") as saved:
        saved.write(archive)
        saved.flush()
        os.fsync(saved.fileno())
    if output.read_bytes() != archive:
        raise ValueError("cache write failure")
    shutil.rmtree(work)
    print(f"{args.panel} complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    parser.add_argument("build", type=Path)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--cpus", nargs=2, type=int)
    collect(parser.parse_args())
