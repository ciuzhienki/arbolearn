# usage: collect.py --program FILE --workers N --seeds FILE --panel PANEL --out FILE
"""Collect a panel on one CPU architecture and store it in paired seed order."""

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from plan import HERE, PANELS, digest, jobs, read_salts, require


def worker(program, part, rows):
    data = "".join(f"{task}\t{i}\t{seed}\n" for task, i, seed in rows)
    with part.open("xb") as handle:
        subprocess.run([program], input=data.encode(), stdout=handle, check=True)
    with part.open("rb") as handle:
        keys = [line.split(b"\t")[1:4] for line in handle if line.startswith(b"P\t")]
    require(
        keys == [line.split(b"\t") for line in data.encode().splitlines()],
        "missing worker output",
    )
    return part


def collect(program, workers, seeds, panel, out):
    require(1 <= workers <= PANELS[panel], "invalid worker count")
    salts = read_salts(seeds, check_source=True)
    if panel.startswith("blind-"):
        locked = json.loads((HERE / "frozen.json").read_text())
        for name in ("registration.json", "selected.tsv"):
            require(
                digest((HERE / name).read_bytes()) == locked[name], f"changed {name}"
            )
    rows = list(jobs(salts, panel))
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            parts = [
                pool.submit(
                    worker,
                    program.resolve(),
                    Path(work) / str(i),
                    rows[len(rows) * i // workers : len(rows) * (i + 1) // workers],
                )
                for i in range(workers)
            ]
        inputs = [future.result() for future in parts]
        expected = hashlib.sha256()
        with (
            out.open("xb") as raw,
            gzip.GzipFile(
                filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6
            ) as stream,
        ):
            for part in inputs:
                with part.open("rb") as handle:
                    while block := handle.read(1 << 20):
                        expected.update(block)
                        stream.write(block)
        with gzip.open(out, "rb") as stream:
            actual = hashlib.file_digest(stream, "sha256")
        require(actual.digest() == expected.digest(), "compression changed records")
        print(f"{panel} {len(rows)} pools {actual.hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", required=True, type=Path)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--seeds", required=True, type=Path)
    parser.add_argument("--panel", required=True, choices=PANELS)
    parser.add_argument("--out", required=True, type=Path)
    collect(**vars(parser.parse_args()))
