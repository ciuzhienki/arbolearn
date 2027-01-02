"""Compile and run one fixed design. The output directory must be new."""

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

from records import HERE, seed

FLAGS = ("--edition=2024", "-Dwarnings", "-Coverflow-checks=yes", "-Copt-level=3")


SOURCES = frozenset(
    [
        "protocol.md",
        "controls.md",
        "moments.md",
        "weights.rs",
        "worker.rs",
        "tests.rs",
        "audit.py",
        "test_audit.py",
        "collect.py",
        "pooled.py",
        "records.py",
        "review.py",
        "statistics_check.py",
        "test_routing.py",
        "../replicas/integral.py",
        "../replicas/choices.tsv",
    ]
)


def check():
    seen = set()
    for row in (HERE / "source.sha256").read_text().splitlines():
        h, path = row.split("  ", 1)
        if (
            path not in SOURCES
            or path in seen
            or hashlib.sha256((HERE / path).read_bytes()).hexdigest() != h
        ):
            raise ValueError(f"unexpected or changed source {path}")
        seen.add(path)
    if seen != SOURCES:
        raise ValueError(f"missing sources {sorted(SOURCES - seen)}")


def run(out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    check()
    key = seed()
    subprocess.run(
        [sys.executable, "-BS", "-m", "unittest", "discover", "-s", HERE], check=True
    )
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        program = Path(folder) / "worker"
        for tests in (True, False):
            subprocess.run(
                [
                    "rustc",
                    *FLAGS,
                    *(["--test"] if tests else []),
                    "worker.rs",
                    "-o",
                    str(program),
                ],
                cwd=HERE,
                check=True,
            )
            if tests:
                subprocess.run([program, "--test-threads=1"], check=True)
        check()
        out.mkdir()
        subprocess.run([program, str(key), out / "requests.bin"], check=True)
        print(
            "Records SHA-256",
            hashlib.sha256((out / "requests.bin").read_bytes()).hexdigest(),
        )
        print("Worker SHA-256", hashlib.sha256(program.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output.resolve())
