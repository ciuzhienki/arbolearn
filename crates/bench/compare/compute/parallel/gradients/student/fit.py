"""Collect fresh single-pass CPU fits using only opened menus."""

import argparse
import gzip
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

from data import NAMES, RATES, SEEDS, inputs, panels
from positions import checksum, encode, expect


def run(folder, train, valid, seed):
    start = perf_counter_ns()
    request, counts = inputs(train, valid, seed)
    body = encode(request)
    before = perf_counter_ns()
    reply = subprocess.run(
        [folder / "train"], input=body, stdout=subprocess.PIPE, check=True
    )
    stop = perf_counter_ns()
    rows = reply.stdout.splitlines(keepends=True)
    expect(len(rows) == len(NAMES) * len(RATES), "model count")
    meta = {
        "seed": seed,
        "request": sha256(body).hexdigest(),
        "counts": counts,
        "data_ns": before - start,
        "compute_ns": stop - before,
    }
    return encode(meta) + b"".join(rows)


def fit(records, folder, output, jobs):
    start = perf_counter_ns()
    train, valid = panels(records)
    output.mkdir(parents=True)
    meta = {
        "rustc": subprocess.check_output(["rustc", "-V"], text=True).strip(),
        "binary": checksum(folder / "train"),
        "inputs": checksum(folder / "rust.sha256"),
        "python": platform.python_version(),
        "arch": platform.machine(),
        "jobs": jobs,
    }
    with ThreadPoolExecutor(jobs) as pool:
        pending = [pool.submit(run, folder, train, valid, s) for s in SEEDS]
        with gzip.open(output / "models.jsonl.gz", "xb", compresslevel=3) as f:
            f.write(encode(meta))
            for seed, item in enumerate(pending):
                f.write(item.result())
                print("completed", seed, flush=True)
    print("elapsed_ns", perf_counter_ns() - start)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--build", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=1)
    args = cli.parse_args()
    fit(args.records, args.build, args.output, args.jobs)
