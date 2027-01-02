"""Run the committed binary on one panel. Only this script, the binary, and the job file travel."""

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def worker(binary, part, rows):
    with part.open("xb") as dst:
        subprocess.run([binary], input=b"".join(rows), stdout=dst, check=True)
    with part.open("rb") as src:
        headers = [
            b"\t".join(line.split(b"\t")[1:4]) + b"\n"
            for line in src
            if line.startswith(b"P\t")
        ]
    if headers != rows:
        raise ValueError("incomplete worker")
    return part


def run(program, jobs, workers, out):
    header, *rows = jobs.read_bytes().splitlines(keepends=True)
    name, panel, n, expected = header.decode("ascii").rstrip().split("\t")
    if name != "priors" or not 1 <= workers <= len(rows) == int(n):
        raise ValueError("invalid job file or worker count")
    if hashlib.sha256(program.read_bytes()).hexdigest() != expected:
        raise ValueError("changed program")
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        with ThreadPoolExecutor(workers) as executor:
            parts = [
                executor.submit(
                    worker,
                    program.resolve(),
                    Path(temp) / str(i),
                    rows[i * len(rows) // workers : (i + 1) * len(rows) // workers],
                )
                for i in range(workers)
            ]
        files = [part.result() for part in parts]
        content = hashlib.sha256()
        with (
            out.open("xb") as raw,
            gzip.GzipFile(
                filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=3
            ) as stream,
        ):
            for file in files:
                with file.open("rb") as src:
                    while block := src.read(1 << 20):
                        content.update(block)
                        stream.write(block)
        with gzip.open(out) as stream:
            if content.digest() != hashlib.file_digest(stream, "sha256").digest():
                raise ValueError("damaged archive")
    receipt = {
        "panel": panel,
        "binary": expected,
        "architecture": platform.machine(),
        "workers": workers,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    with out.with_suffix(".json").open("x") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
        f.write("\n")
    print(panel, len(rows), "pools", content.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
