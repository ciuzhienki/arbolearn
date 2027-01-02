# usage: python3 -BS checks/recovery.py DIRECTORY
"""Exercise additional interruption tests in a separate CPU build."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

CHECKS = Path(__file__).resolve().parent
sys.path.insert(0, str(CHECKS.parent))

import build
from records import HERE, require, verify


def run(directory):
    verify(HERE / "collector.sha256", HERE)
    verify(CHECKS / "recovery.sha256", CHECKS)
    inputs = build.fingerprint()
    require(
        f"{hashlib.sha256(inputs).hexdigest()}  inputs.sha256\n"
        == (HERE / "worker.sha256").read_text(),
        "worker inputs changed",
    )
    build.stage(directory)
    base = directory / "bench/stream"
    shutil.copyfile(CHECKS / "observer.rs", base / "observer.rs")
    with (base / "window.rs").open("a") as stream:
        stream.write('\n#[path = "observer.rs"]\nmod observer;\n')
    subprocess.run(
        [
            "cargo",
            "test",
            "--manifest-path",
            directory / "Cargo.toml",
            "--offline",
            "--locked",
            "--release",
            "--example",
            "q_stream",
            "--features",
            "cpu-fast,mlp-plan",
            "stream::",
            "--",
            "--test-threads=1",
            "--show-output",
        ],
        check=True,
        env=os.environ | {"RAYON_NUM_THREADS": "1"},
    )
    verify(CHECKS / "recovery.sha256", CHECKS)
    require(inputs == build.fingerprint(), "inputs changed during verification")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, usage="python3 -BS checks/recovery.py DIRECTORY"
    )
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory.resolve())
