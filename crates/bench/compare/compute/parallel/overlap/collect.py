"""Run contiguous Rust shards locally. This runner never needs a research key."""
# usage: python3 -BS collect.py PHASE WORDS SHA256 EXECUTABLE NEW_DIRECTORY [--jobs N]

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter_ns

from archive import receipt
from catalog import PACKET, PHASES, RECORD
from geometry import SETTINGS, VARIANTS


def collect(binary, words, n, out, jobs):
    if n <= 0 or jobs not in (1, 2, 4) or n % jobs:
        raise ValueError("use 1, 2, or 4 equal shards")
    width = n // jobs
    raw = PACKET.size * len(SETTINGS)
    if len(words) != n * raw:
        raise ValueError("incomplete words")
    out.mkdir(parents=False, exist_ok=False)
    logs = [out / f"{i:02d}.time" for i in range(jobs)]

    def run(i):
        first = i * width
        with logs[i].open("xb") as handle:
            result = subprocess.run(
                [str(binary.resolve()), str(first), str(width)],
                input=words[first * raw : (first + width) * raw],
                stdout=subprocess.PIPE,
                stderr=handle,
                check=True,
            )
        if len(result.stdout) != width * len(SETTINGS) * len(VARIANTS) * RECORD.size:
            raise ValueError("incomplete outcome shard")
        return result.stdout

    executable_sha = hashlib.sha256(binary.read_bytes()).hexdigest()
    start = perf_counter_ns()
    checksum = hashlib.sha256()
    with (
        ThreadPoolExecutor(max_workers=jobs) as workers,
        (out / "scores.bin").open("xb") as stream,
    ):
        for chunk in workers.map(run, range(jobs)):
            checksum.update(chunk)
            stream.write(chunk)
    elapsed = perf_counter_ns() - start
    if executable_sha != hashlib.sha256(binary.read_bytes()).hexdigest():
        raise ValueError("binary changed during collection")
    data = receipt(logs, n, elapsed, executable_sha, words, checksum.hexdigest())
    with (out / "run.json").open("x") as stream:
        json.dump(data, stream, allow_nan=False)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=PHASES)
    p.add_argument("words", type=Path)
    p.add_argument("digest", help="SHA-256 of the expanded stream")
    p.add_argument("executable", type=Path)
    p.add_argument("new_directory", type=Path)
    p.add_argument("--jobs", type=int, default=1, choices=(1, 2, 4))
    args = p.parse_args()
    data = args.words.read_bytes()
    if hashlib.sha256(data).hexdigest() != args.digest:
        p.error("packet fingerprint mismatch")
    print(
        json.dumps(
            collect(
                args.executable,
                data,
                PHASES[args.phase][0],
                args.new_directory,
                args.jobs,
            )
        )
    )


if __name__ == "__main__":
    main()
