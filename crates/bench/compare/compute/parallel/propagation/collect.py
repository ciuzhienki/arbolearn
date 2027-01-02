"""Run a prebuilt, hashed comparison once. Each cold invocation gets a new process."""

import argparse
import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from time import monotonic_ns

from jobs import ROUNDS, cold, digest, lines, requests, require, unusual, verify_inputs

FIELDS = (
    "timestamp,pstate,utilization.gpu,clocks.sm,temperature.gpu,power.draw,memory.used"
)


def host(path, cores, done):
    """Sample machine-wide busy time and per-core clocks, independently of the driver."""
    with path.open("x") as out:
        while True:
            row = Path("/proc/stat").read_text().splitlines()[0].split()
            total = sum(map(int, row[1:9]))
            idle = int(row[4]) + int(row[5])
            clocks = []
            for cpu in cores:
                freq = Path(
                    f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq"
                )
                clocks.append(freq.read_text().strip() if freq.is_file() else "-")
            print(monotonic_ns(), total, idle, *clocks, file=out, sep="\t")
            if done.wait(0.25):
                break


@contextmanager
def monitor(target, cores):
    with target.open("xb") as out:
        process = subprocess.Popen(
            [
                "nvidia-smi",
                f"--query-gpu={FIELDS}",
                "-i",
                "0",
                "--format=csv,noheader,nounits",
                "-lms",
                "250",
            ],
            stdout=out,
        )
        done = Event()
        sampler = Thread(target=host, args=(target.with_name("cpu.tsv"), cores, done))
        try:
            sampler.start()
            yield
            require(process.poll() is None, "telemetry stopped early")
        finally:
            done.set()
            process.terminate()
            process.wait()
            if sampler.ident is not None:
                sampler.join()


def invoke(binary, text, rounds, output, **env):
    start = monotonic_ns()
    subprocess.run(
        [str(binary), str(rounds)],
        input=text.encode(),
        stdout=output,
        check=True,
        env={**os.environ, **env},
    )
    return monotonic_ns() - start


def collect(binary, records):
    rows = requests(verify_inputs())
    stamp = digest(binary.read_bytes())
    device = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version",
            "-i",
            "0",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    records.mkdir(parents=True)
    (records / "cases.tsv").write_text(lines(rows))
    meta = {
        "binary": stamp,
        "gpu": device,
        "interval_ms": 250,
        "fields": FIELDS,
        "rounds": ROUNDS,
        "cpus": sorted(os.sched_getaffinity(0)),
        "cold_process_ns": [],
    }
    with (records / "cold.tsv").open("xb") as out:
        for row in cold(rows):
            with tempfile.TemporaryDirectory() as folder:
                elapsed = invoke(
                    binary,
                    lines([row]),
                    0,
                    out,
                    CUDA_CACHE_PATH=folder,
                    XDG_CACHE_HOME=folder,
                )
            meta["cold_process_ns"].append(elapsed)
    with (
        monitor(records / "gpu.csv", meta["cpus"]),
        (records / "main.tsv").open("xb") as out,
    ):
        meta["main_ns"] = invoke(binary, lines(rows), ROUNDS, out)
    repeat = unusual(rows, (records / "main.tsv").read_text())
    if repeat:
        with (records / "diagnostic.tsv").open("xb") as out:
            meta["diagnostic_ns"] = invoke(binary, lines(repeat), 2 * ROUNDS, out)
    require(digest(binary.read_bytes()) == stamp, "binary changed during collection")
    (records / "run.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print("Requests", len(rows), "diagnostic repeats", len(repeat))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    collect(args.binary.resolve(strict=True), args.records)
